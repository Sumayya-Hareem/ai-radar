"""The daily run: slots, topic rotation, repeats, stale posts and plain-language checks."""

import sqlite3

import pytest

from ai_radar import verify
from ai_radar.compare import ROTATION, Plan, Story, plan_slot, same_story
from ai_radar.daily import run_daily, slots
from ai_radar.db import Store
from ai_radar.draft import draft_post
from ai_radar.heuristics import looks_relevant
from ai_radar.llm import MockLLM
from ai_radar.models import Item, Post, Triage
from ai_radar.util import days_ago_iso
from conftest import ROOT

DAILY = str(ROOT / "data" / "fixtures" / "daily_items.json")


def story(i, title, age=0.2, score=8, category="other", product="", purpose="", topic="ai"):
    return (Item(id=i, source="S", title=title, url=f"https://x.example/{i}", published=days_ago_iso(age)),
            Triage(item_id=i, is_ai=topic == "ai", topic=topic, category=category, product=product,
                   purpose=purpose, score=score))


def test_daily_makes_a_top_story_and_one_rotating_post(store, settings):
    out = run_daily(settings, store, MockLLM(), fixture=DAILY, day="2026-12-28")
    posts = {p["slot"]: p for p in store.list_posts()}
    assert set(posts) == {"top", "rotating-1"} and set(out["results"]) == set(posts)
    assert posts["top"]["kind"] == "news" and posts["rotating-1"]["kind"] in ROTATION
    assert all(p["flags"] == [] and p["day"] == "2026-12-28" for p in posts.values())


def test_rerun_same_day_adds_nothing_but_replaces_a_rejected_post(store, settings):
    run_daily(settings, store, MockLLM(), fixture=DAILY, day="d1")
    assert run_daily(settings, store, MockLLM(), no_ingest=True, day="d1")["results"] == {}
    first = next(p for p in store.list_posts() if p["slot"] == "rotating-1")
    store.set_status(first["id"], "rejected")
    out = run_daily(settings, store, MockLLM(), no_ingest=True, day="d1")
    assert set(out["results"]) == {"rotating-1"} and out["results"]["rotating-1"]["post_id"]
    again = store.get_post(out["results"]["rotating-1"]["post_id"])
    assert again["lead_item_id"] != first["lead_item_id"]


def test_rotation_covers_different_topics_across_days(store, settings):
    run_daily(settings, store, MockLLM(), fixture=DAILY, day="d1")
    run_daily(settings, store, MockLLM(), no_ingest=True, day="d2")
    kinds = [p["kind"] for p in store.list_posts() if p["slot"] == "rotating-1"]
    assert len(kinds) == 2 and len(set(kinds)) == 2


def test_the_same_news_from_two_sites_is_posted_once(store, settings):
    settings.posts_per_day = 5
    for day in ("d1", "d2", "d3"):
        run_daily(settings, store, MockLLM(), fixture=DAILY, day=day)
    leads = store.get_items(list(store.used_lead_ids())).values()
    assert sum("Beacon 4" in i.title for i in leads) == 1


def test_quiet_day_makes_no_filler(store, settings):
    settings.min_score = 11
    out = run_daily(settings, store, MockLLM(), fixture=DAILY)
    assert not store.list_posts() and all("skipped" in r["message"] for r in out["results"].values())


def test_one_failed_slot_does_not_stop_the_other(store, settings):
    class FailTop(MockLLM):
        def complete_json(self, task, system, user, retries=1):
            if task == "draft" and '"kind": "news"' in user:
                return {"nope": 1}
            return super().complete_json(task, system, user, retries)

    out = run_daily(settings, store, FailTop(), fixture=DAILY)
    assert not out["results"]["top"].get("post_id") and out["results"]["rotating-1"]["post_id"]


@pytest.mark.parametrize("n,expected", [(1, ["top"]), (2, ["top", "rotating-1"]), (5, ["top"] + [f"rotating-{i}" for i in range(1, 5)])])
def test_slots(n, expected):
    assert slots(n) == expected


def test_top_story_is_fresh_ai_news(settings):
    pairs = [story("old", "Older giant story", age=2.5, score=10), story("q", "Qubit record", score=10, topic="quantum"),
             story("new", "Today solid story", score=7)]
    assert plan_slot("top", pairs, [], settings).lead.item.id == "new"
    assert plan_slot("top", pairs[:2], [], settings) is None


def test_rotation_skips_empty_topics_and_never_repeats_one_in_a_day(settings):
    pairs = [story("q", "Qubit record set", topic="quantum"),
             story("m", "Acme ships Zed", category="model_launch", product="Zed", purpose="foundation model")]
    assert plan_slot("rotating-1", pairs, [], settings).kind == "quantum"
    assert plan_slot("rotating-1", pairs, [], settings, last_used={"quantum": 3}).kind == "model"
    assert plan_slot("rotating-2", pairs, [pairs[0]], settings, kinds_today={"quantum"}).kind == "model"
    assert plan_slot("rotating-1", pairs, [], settings, kinds_today={"quantum", "model"}) is None


def test_company_topic_needs_a_big_company(settings):
    small = story("s", "Tiny startup raises money", category="business")
    big = story("b", "Microsoft raises Copilot price", category="business")
    assert plan_slot("rotating-1", [small], [], settings) is None
    assert plan_slot("rotating-1", [small, big], [], settings).lead.item.id == "b"


@pytest.mark.parametrize("a,b,same", [
    ("OpenAI releases Orion voice app for phones", "Orion voice app for phones is here, says OpenAI", True),
    ("Google cuts Gemini prices for students", "Google opens Gemini lab in Karachi", False),
])
def test_same_story_by_title(a, b, same):
    assert same_story(Story(*story("a", a)), Story(*story("b", b))) is same


def test_stale_unapproved_posts_expire_but_approved_ones_stay(store, settings):
    run_daily(settings, store, MockLLM(), fixture=DAILY, day="d1")
    top, rotating = sorted(store.list_posts(), key=lambda p: p["slot"] != "top")
    store.set_status(top["id"], "approved")
    store.conn.execute("UPDATE posts SET created_at = ?", (days_ago_iso(5),))
    assert store.expire_stale(settings.expire_days) == 1
    assert store.get_post(top["id"])["status"] == "approved"
    assert store.get_post(rotating["id"])["status"] == "expired"


def test_a_database_from_the_first_version_still_opens(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE posts (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, kind TEXT, status TEXT, "
                 "lead_item_id TEXT, headline TEXT, post TEXT, flags TEXT, out_dir TEXT)")
    post = Post(kind="launch", headline="H", caption="c", slides=[{"title": "t"}] * 3)
    conn.execute("INSERT INTO posts VALUES (1,'2026-12-12T00:00:00Z','launch','draft','x','H',?,'[]','')",
                 (post.model_dump_json(exclude={"glossary"}),))
    conn.commit()
    conn.close()
    (old,) = Store(path).list_posts()
    assert old["slot"] == "" and old["post"].glossary == []
    assert Store(path).expire_stale(2) == 0  # only daily posts expire


def test_quantum_news_passes_the_free_filter():
    assert looks_relevant("Record set with 100 qubits") and not looks_relevant("New bike lanes approved")


def test_unexplained_jargon_and_long_points_are_flagged():
    def post(bullet, glossary=()):
        return Post(kind="news", headline="H", caption="c", glossary=list(glossary),
                    slides=[{"title": "t", "bullets": [bullet]}] * 3)

    assert [f.code for f in verify.plain_language_flags(post("It has more qubits"))] == ["jargon"]
    explained = [{"term": "Qubits", "meaning": "Building blocks of a quantum computer."}]
    assert verify.plain_language_flags(post("It has more qubits", explained)) == []
    assert "long_text" in {f.code for f in verify.plain_language_flags(post("word " * 31))}


def test_a_headline_without_a_readable_article_is_never_posted(store, settings, monkeypatch):
    monkeypatch.setattr("ai_radar.graph.article.fetch_text", lambda url: "" if "rumour" in url else "Real reporting. " * 20)
    pairs = [story("rumour", "Shocking claim about an AI lab", score=10), story("solid", "Acme opens an AI lab", score=7)]
    store.upsert_items([i for i, _ in pairs])
    for _, t in pairs:
        store.save_triage(t)
    monkeypatch.setattr("ai_radar.graph.ingest.ingest_all", lambda feeds: ([], {}))
    settings.posts_per_day = 1
    run_daily(settings, store, MockLLM())
    (post,) = store.list_posts()
    assert post["lead_item_id"] == "solid"


def test_an_impossible_comparison_gives_its_slot_to_another_topic(store, settings):
    class Refuses(MockLLM):
        def complete_json(self, task, system, user, retries=1):
            if task == "draft" and '"kind": "comparison"' in user:
                return {"not_comparable": True}
            return super().complete_json(task, system, user, retries)

    out = run_daily(settings, store, Refuses(), fixture=DAILY, day="d1")
    assert out["results"]["rotating-1"]["post_id"]
    assert {p["kind"] for p in store.list_posts() if p["slot"] == "rotating-1"} == {"quantum"}


def test_unrelated_news_about_two_big_models_is_not_compared(settings):
    news = [story("g", "Google adds guardrails to Gemini", category="feature_update", product="Gemini", purpose="foundation model"),
            story("c", "Claude Opus 5.6 is out", category="model_launch", product="Claude Opus 5.6", purpose="foundation model"),
            story("c2", "Claude changes its billing", category="model_launch", product="Claude", purpose="foundation model")]
    assert plan_slot("rotating-1", news, [], settings).kind != "comparison"
    rival = story("r", "Zed 2 is out", category="model_launch", product="Zed 2", purpose="foundation model")
    plan = plan_slot("rotating-1", [*news, rival], [], settings)
    assert plan.kind == "comparison" and len(plan.stories()) == 2


def test_unused_sources_and_glossary_words_are_dropped(settings):
    class Extra(MockLLM):
        def complete_json(self, *a, **k):
            return {"kind": "news", "headline": "Acme uses Git for quantum work", "caption": "ok?", "source_item_ids": ["a", "unused"],
                    "slides": [{"title": "t", "bullets": ["Plain words"], "sources": ["a"]}] * 3,
                    "glossary": [{"term": "Git data", "meaning": "m"}, {"term": "Benchmark", "meaning": "m"},
                                 {"term": "post-quantum cryptography", "meaning": "m"}]}

    post = draft_post(Extra(), Plan("news", Story(*story("a", "Acme"))), settings)
    assert post.all_source_ids() == ["a"] and [(t.term, t.meaning) for t in post.glossary] == [("Git data", "M")]
