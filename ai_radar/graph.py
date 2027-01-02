"""LangGraph orchestration.

    ingest -> triage -> select -+-> draft -> verify -+-> render -> save -> END
                                |    |  ^          |
                                |    |  +- revise -+   (retry with the flags as feedback)
                                |    +-> END  (drafting failed twice)
                                +-> END  (nothing eligible)
"""

import logging
from pathlib import Path
from typing import Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from . import article, compare, draft, ingest, render, triage, verify
from .compare import Plan
from .config import Settings
from .db import Store
from .draft import DraftError, NotComparable
from .llm import BaseLLM, LLMError
from .models import Post
from .util import utcnow

log = logging.getLogger("ai_radar.graph")

FACE_OFF_TRIES = 3  # each try costs one request to the model


class State(TypedDict, total=False):
    mode: str  # auto | launch | comparison
    fixture: Optional[str]  # path to offline demo data instead of live feeds
    no_ingest: bool
    no_triage: bool
    read_articles: bool  # fetch the full text of the chosen stories before drafting
    slot: str  # daily run only: "news", "face-off" or "quantum"
    collect_only: bool  # no post is planned today, so stop once the news is sorted
    day: str
    new_items: int
    feed_errors: dict
    triage_stats: dict
    plan: Optional[Plan]
    post: Optional[Post]
    flags: list
    attempt: int
    feedback: list
    files: list
    not_comparable: list  # leads whose sources did not support a face-off
    busy: bool  # the model was unreachable, as opposed to a quiet news day
    post_id: Optional[int]
    message: str


def build_graph(settings: Settings, store: Store, llm: BaseLLM) -> Any:
    def n_ingest(state: State) -> dict:
        if state.get("no_ingest"):
            return {"new_items": 0, "feed_errors": {}}
        if state.get("fixture"):
            items, errors = ingest.load_fixture(state["fixture"]), {}
        else:
            items, errors = ingest.ingest_all(ingest.load_feeds(settings.feeds_path))
        return {"new_items": store.upsert_items(items), "feed_errors": errors}

    def n_triage(state: State) -> dict:
        if state.get("no_triage"):
            return {"triage_stats": {}}
        return {"triage_stats": triage.run_triage(store, llm, settings)}

    def _select_daily(state: State) -> dict:
        pairs = store.triaged_pairs(settings.compare_window_days)
        covered = store.recent_leads(settings.compare_window_days)
        thin: set[str] = set()  # stories we only have a headline for: never write a post from those
        refused = set(state.get("not_comparable") or [])
        quantum_due = (state["slot"] == "news"
                       and not store.made_recently("quantum", settings.quantum_every_days))
        for _ in range(8):
            plan = None
            if state["slot"] != "face-off" or len(refused) < FACE_OFF_TRIES:
                plan = compare.plan_slot(state["slot"], pairs, covered, settings, skip=thin, not_comparable=refused,
                                         quantum_due=quantum_due)
            if plan is None and state["slot"] == "face-off":  # no fair match this week, so use the day for news
                plan = compare.plan_slot("news", pairs, covered, settings, skip=thin)
            if plan is None:
                break
            if state.get("read_articles"):
                for s in plan.stories():
                    s.item = article.enrich(s.item)
                    store.update_summary(s.item)
                headline_only = {s.item.id for s in plan.stories() if len(s.item.summary) < article.MIN_EVIDENCE}
                if headline_only:
                    log.info("skipping %d story(ies) with no readable article", len(headline_only))
                    thin |= headline_only
                    continue
            log.info("selected %s for %s: %s", plan.kind, state["slot"], plan.lead.item.title)
            llm.fresh_start()  # writing matters most, so give the best model another chance
            return {"plan": plan, "attempt": 0, "feedback": []}
        stats = state.get("triage_stats") or {}
        if stats.get("failed") and not stats.get("classified"):
            return {"plan": None, "busy": True, "message": "The AI model did not answer, so no new stories could be judged. "
                                                           "Nothing is lost. Run this again in an hour or so."}
        return {"plan": None, "message": "No fresh story was strong enough, so there is no post today."}

    def n_select(state: State) -> dict:
        if state.get("collect_only"):
            return {"plan": None, "message": "No post is planned for today. The news was collected."}
        if state.get("slot"):
            return _select_daily(state)
        plan = compare.plan_post(store.triaged_pairs(settings.compare_window_days), store.used_lead_ids(),
                                 settings, state.get("mode", "auto"), store.last_post_kind())
        if plan is None:
            return {"plan": None, "message": "No eligible story: nothing new scored high enough "
                                            f"(min score {settings.min_score}) for mode '{state.get('mode', 'auto')}'."}
        log.info("selected %s: %s (%d peers)", plan.kind, plan.lead.item.title, len(plan.peers))
        return {"plan": plan, "attempt": 0, "feedback": []}

    def n_draft(state: State) -> dict:
        attempt = state.get("attempt", 0) + 1
        try:
            post = draft.draft_post(llm, state["plan"], settings, state.get("feedback") or None,
                                    state.get("post"))
        except NotComparable as exc:
            log.info("%s Trying other tools.", exc)
            return {"post": None, "message": str(exc),
                    "not_comparable": [*(state.get("not_comparable") or []), state["plan"].lead.item.id]}
        except (DraftError, LLMError) as exc:
            if state.get("post"):  # a fix was refused: keep the first draft, with its flags showing
                log.warning("revision failed, keeping the flagged draft: %s", exc)
                return {"attempt": settings.max_revisions + 1}
            # End the run cleanly; nothing half-written is saved.
            log.warning("drafting failed: %s", exc)
            return {"post": None, "attempt": attempt, "message": f"Drafting failed: {exc}"}
        return {"post": post, "attempt": attempt}

    def n_verify(state: State) -> dict:
        evidence = [s.item for s in state["plan"].stories()]
        flags = verify.verify_post(state["post"], evidence)
        log.info("verify attempt %d: %d flag(s)", state["attempt"], len(flags))
        return {"flags": [f.to_dict() for f in flags]}

    def n_render(state: State) -> dict:
        plan, post = state["plan"], state["post"]
        items = {s.item.id: s.item for s in plan.stories()}
        post.theme = render.next_theme(store.recent_themes())
        stamp = utcnow().strftime("%Y%m%d-%H%M%S")
        out_dir = settings.out_dir / "-".join(x for x in (stamp, state.get("slot"), plan.kind) if x)
        files = render.render_post(post, items, out_dir, brand=settings.brand_name,
                                   handle=settings.brand_handle, date_str=utcnow().strftime("%d %b %Y"))
        return {"files": [str(f) for f in files], "post": post}

    def n_save(state: State) -> dict:
        out_dir = str(Path(state["files"][0]).parent) if state.get("files") else ""
        post_id = store.save_post(state["post"], state.get("flags", []), out_dir, state["plan"].lead.item.id,
                                  slot=state.get("slot", ""), day=state.get("day", ""))
        return {"post_id": post_id, "message": f"Saved post #{post_id} with {len(state['files'])} slides."}

    def after_select(state: State) -> str:
        return "draft" if state.get("plan") else "end"

    def after_draft(state: State) -> str:
        if state.get("post"):
            return "verify"
        retry = state["plan"].kind == "comparison" and state["plan"].lead.item.id in (state.get("not_comparable") or [])
        return "select" if retry else "end"

    def after_verify(state: State) -> str:
        revisable = [f for f in state.get("flags", []) if f["revisable"]]
        if revisable and state.get("attempt", 0) <= settings.max_revisions:
            return "revise"
        return "render"

    def n_revise(state: State) -> dict:
        return {"feedback": [f["message"] for f in state["flags"] if f["revisable"]]}

    g = StateGraph(State)
    for name, fn in [("ingest", n_ingest), ("triage", n_triage), ("select", n_select), ("draft", n_draft),
                     ("verify", n_verify), ("revise", n_revise), ("render", n_render), ("save", n_save)]:
        g.add_node(name, fn)
    g.add_edge(START, "ingest")
    g.add_edge("ingest", "triage")
    g.add_edge("triage", "select")
    g.add_conditional_edges("select", after_select, {"draft": "draft", "end": END})
    g.add_conditional_edges("draft", after_draft, {"verify": "verify", "select": "select", "end": END})
    g.add_conditional_edges("verify", after_verify, {"revise": "revise", "render": "render"})
    g.add_edge("revise", "draft")
    g.add_edge("render", "save")
    g.add_edge("save", END)
    return g.compile()


def run_pipeline(settings: Settings, store: Store, llm: BaseLLM, **state) -> State:
    return build_graph(settings, store, llm).invoke(state)
