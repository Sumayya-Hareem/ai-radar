"""Command line: python -m ai_radar <command>"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import requests

from . import ingest
from .cloud import Cloud
from .cloud_state import StateBranch
from .config import Settings
from .daily import run_daily
from .db import STATUSES, Store
from .github_review import GitHubReview
from .graph import run_pipeline
from .instagram import Instagram, InstagramError
from .llm import LLMError, make_llm
from .render import render_post

SLOTS = ("top", "rotating-1", "face-off")


def _settings(args: argparse.Namespace) -> Settings:
    return Settings.from_env(provider=getattr(args, "provider", None))


def cmd_run(args) -> int:
    settings = _settings(args)
    try:
        llm = make_llm(settings)
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    store = Store(settings.db_path)
    print(f"provider={llm.name}  db={settings.db_path}")
    result = run_pipeline(settings, store, llm, mode=args.mode, fixture=args.fixture, no_ingest=args.no_ingest)
    for name, err in (result.get("feed_errors") or {}).items():
        print(f"  feed failed: {name}: {err}")
    print(f"new items: {result.get('new_items', 0)}   triage: {result.get('triage_stats')}")
    print(result.get("message", ""))
    for f in result.get("flags") or []:
        print(f"  flag [{f['code']}] {f['message']}")
    for path in result.get("files") or []:
        print(f"  {path}")
    return 0 if result.get("post_id") or not result.get("plan") else 1


def cmd_daily(args) -> int:
    settings = _settings(args)
    try:
        llm = make_llm(settings)
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    out = run_daily(settings, Store(settings.db_path), llm, fixture=args.fixture, no_ingest=args.no_ingest,
                    slot=args.slot)
    print(f"{out['day']}  provider={llm.name}")
    if out["expired"]:
        print(f"dropped {out['expired']} old unapproved post(s)")
    if out["already"]:
        print(f"already made today: {', '.join(out['already'])}")
    failed = False
    for n, (slot, r) in enumerate(out["results"].items()):
        if n == 0:
            for name, err in (r.get("feed_errors") or {}).items():
                print(f"  feed failed: {name}: {err}")
            print(f"new items: {r.get('new_items', 0)}   triage: {r.get('triage_stats')}")
        post = r.get("post")
        if r.get("post_id"):
            print(f"[{slot}] #{r['post_id']} {post.kind}: {post.headline}  ({len(r.get('flags') or [])} flags)")
        else:
            failed = failed or bool(r.get("plan") or r.get("busy"))
            print(f"[{slot}] {r.get('message')}")
    if settings.demo_warning() and not args.fixture:
        print(f"\n*** {settings.demo_warning()} ***\n")
    print("Review them with: streamlit run app.py")
    return 1 if failed else 0


def _instagram() -> Instagram | None:
    token = os.environ.get("INSTAGRAM_TOKEN", "").strip()
    return Instagram(token, os.environ.get("INSTAGRAM_USERNAME", "")) if token else None


def _preview(settings: Settings, slot: str) -> int:
    """Try the writing on today's real news. Nothing is saved, sent or posted."""
    store = Store(settings.db_path)
    out = run_daily(settings, store, make_llm(settings), day="preview", slot=slot)
    (r,) = out["results"].values()
    print(r.get("message"))
    if not r.get("post_id"):
        return 1
    post = r["post"]
    items = store.get_items([r["plan"].lead.item.id, *post.all_source_ids()])
    print("PREVIEW " + json.dumps({"post": post.model_dump(), "flags": r["flags"],
                                   "items": [i.model_dump() for i in items.values()]}))
    return 0


def cmd_cloud(args) -> int:
    """Used by the GitHub workflows. See docs/automation.md."""
    if args.action == "check":
        insta = _instagram()
        if insta is None:
            print("INSTAGRAM_TOKEN is not set yet.", file=sys.stderr)
            return 1
        try:
            print(f"Connected to @{insta.account()['username']}. Nothing was posted.")
        except InstagramError as exc:
            print(f"Not connected: {exc}", file=sys.stderr)
            print("\n".join(insta.diagnose()), file=sys.stderr)
            return 1
        return 0

    repo = os.environ["GITHUB_REPOSITORY"]
    state = StateBranch(f"https://github.com/{repo}")
    state.load()
    settings = _settings(args)
    settings.db_path, settings.out_dir = state.folder / "radar.db", state.folder / "posts"
    if args.action == "preview":
        return _preview(settings, args.slot)
    cloud = Cloud(settings, Store(settings.db_path), GitHubReview(repo, os.environ["GITHUB_TOKEN"]), state.save,
                  f"https://raw.githubusercontent.com/{repo}/{state.branch}/posts", _instagram(),
                  float(os.environ.get("POST_GAP_HOURS") or Cloud.gap_hours))
    if args.action == "answers":
        if settings.provider != "mock":
            cloud.llm = make_llm(settings)
        cloud.handle_answers()
        cloud.review.answer_practice()
        return 0
    if args.action == "practice":
        cloud.send_practice()
        return 0
    try:
        out = cloud.make_posts(make_llm(settings))
    except (LLMError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for slot, r in out["results"].items():
        print(f"[{slot}] {r.get('message')}")
        for name, err in (r.get("feed_errors") or {}).items():
            print(f"  feed failed: {name}: {err}")
    return 1 if any(r.get("busy") or r.get("plan") and not r.get("post_id") for r in out["results"].values()) else 0


def cmd_posts(args) -> int:
    store = Store(_settings(args).db_path)
    posts = store.list_posts(args.status)
    if not posts:
        print("no posts yet")
    for p in posts:
        print(f"#{p['id']:<3} {p['status']:<9} {p['kind']:<10} flags={len(p['flags'])}  {p['headline']}")
    return 0


def _set_status(args, status: str) -> int:
    store = Store(_settings(args).db_path)
    if not store.get_post(args.post_id):
        print(f"no post #{args.post_id}", file=sys.stderr)
        return 1
    store.set_status(args.post_id, status)
    print(f"post #{args.post_id} -> {status}")
    return 0


def cmd_rerender(args) -> int:
    settings = _settings(args)
    store = Store(settings.db_path)
    rec = store.get_post(args.post_id)
    if not rec:
        print(f"no post #{args.post_id}", file=sys.stderr)
        return 1
    items = store.get_items(rec["post"].all_source_ids())
    paths = render_post(rec["post"], items, rec["out_dir"], brand=settings.brand_name,
                        handle=settings.brand_handle, date_str=rec["created_at"][:10])
    print(f"re-rendered {len(paths)} slides in {rec['out_dir']}")
    return 0


def cmd_feeds_check(args) -> int:
    """Try every feed once and report. Run this on your own machine before the first real run."""
    settings = _settings(args)
    feeds = ingest.load_feeds(settings.feeds_path)
    session = requests.Session()
    session.headers["User-Agent"] = ingest.USER_AGENT
    bad = 0
    for feed in feeds:
        try:
            n = len(ingest._fetch_one(feed, session, 20))
            print(f"  ok    {feed['name']:<22} {n} items")
        except Exception as exc:
            bad += 1
            print(f"  FAIL  {feed['name']:<22} {type(exc).__name__}: {str(exc)[:90]}")
    print(f"{len(feeds) - bad}/{len(feeds)} feeds reachable")
    return 0 if not bad else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ai_radar", description="AI news to reviewed Instagram carousels.")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="run the full pipeline once")
    p.add_argument("--mode", choices=["auto", "launch", "comparison"], default="auto")
    p.add_argument("--fixture", help="use offline demo data (e.g. data/fixtures/sample_items.json)")
    p.add_argument("--no-ingest", action="store_true", help="skip fetching; use what is already stored")
    p.add_argument("--provider", choices=["mock", "gemini", "ollama"], help="override LLM_PROVIDER")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("daily", help="make today's posts: the top AI story plus rotating topics")
    p.add_argument("--slot", choices=SLOTS, help="make only this one")
    p.add_argument("--fixture", help="use offline demo data (e.g. data/fixtures/daily_items.json)")
    p.add_argument("--no-ingest", action="store_true", help="skip fetching; use what is already stored")
    p.add_argument("--provider", choices=["mock", "gemini", "ollama"], help="override LLM_PROVIDER")
    p.set_defaults(fn=cmd_daily)

    p = sub.add_parser("cloud", help="used by the GitHub workflows: make posts, read answers, check Instagram")
    p.add_argument("action", choices=["make", "answers", "check", "practice", "preview"])
    p.add_argument("--slot", choices=SLOTS, default="top", help="for preview: the kind of post")
    p.set_defaults(fn=cmd_cloud)

    p = sub.add_parser("posts", help="list generated posts")
    p.add_argument("--status", choices=list(STATUSES))
    p.set_defaults(fn=cmd_posts)

    for name, status in (("approve", "approved"), ("reject", "rejected")):
        p = sub.add_parser(name, help=f"mark a post {status}")
        p.add_argument("post_id", type=int)
        p.set_defaults(fn=lambda a, s=status: _set_status(a, s))

    p = sub.add_parser("rerender", help="re-render a post's slides (after editing)")
    p.add_argument("post_id", type=int)
    p.set_defaults(fn=cmd_rerender)

    p = sub.add_parser("feeds-check", help="test that every feed in feeds.yaml responds")
    p.set_defaults(fn=cmd_feeds_check)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
