"""The daily run: slots, topic rotation, repeats, stale posts and plain-language checks."""

import json
import sqlite3

import pytest

from ai_radar import verify
from ai_radar.compare import ROTATION, Plan, Story, plan_slot, same_story
from ai_radar.daily import run_daily, slots_for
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


TUE, SUN = "2027-01-05", "2027-01-10"


def run(settings, store, day, llm=None, **kw):
    return run_daily(settings, store, llm or MockLLM(), fixture=DAILY, day=day, **kw)["results"]


def test_two_posts_a_day_with_a_face_off_on_sunday(store, settings):
    assert slots_for(TUE, settings) == ["top", "rotating-1"] and slots_for(SUN, settings) == ["top", "face-off"]
    assert list(run(settings, store, TUE)) == ["top", "rotating-1"]
    assert list(run(settings, store, SUN)) == ["top", "face-off"]
    kinds = {(p["day"], p["slot"]): p["kind"] for p in store.list_posts()}
    assert kinds[TUE, "top"] == kinds[SUN, "top"] == "news"
    assert kinds[TUE, "rotating-1"] in ROTATION and kinds[SUN, "face-off"] == "comparison"
    assert all(p["flags"] == [] and p["post"].take for p in store.list_posts())


def test_the_number_of_posts_can_change(settings):
    settings.posts_per_day = 1
    assert slots_for(SUN, settings) == ["top", "face-off"] and slots_for(TUE, settings) == ["top"]
    settings.posts_per_day = 3
    assert slots_for(SUN, settings) == ["top", "face-off", "rotating-2"]


def test_rerun_same_day_adds_nothing_but_replaces_a_rejected_post(store, settings):
    run(settings, store, TUE)
    assert run(settings, store, TUE) == {}
    first = next(p for p in store.list_posts() if p["slot"] == "rotating-1")
    store.set_status(first["id"], "rejected")
    out = run(settings, store, TUE)
    assert list(out) == ["rotating-1"] and store.get_post(out["rotating-1"]["post_id"])["lead_item_id"] != first["lead_item_id"]


def test_one_failed_slot_does_not_stop_the_other(store, settings):
    class FailTop(MockLLM):
        def complete_json(self, task, system, user, retries=1):
            if task == "draft" and '"kind": "news"' in user:
                return {"nope": 1}
            return super().complete_json(task, system, user, retries)

    out = run(settings, store, TUE, FailTop())
    assert not out["top"].get("post_id") and out["rotating-1"]["post_id"]


def test_the_same_news_from_two_sites_is_posted_once(store, settings):
    for day in range(1, 7):
        run(settings, store, f"d{day}", slot="rotating-1")
    leads = store.get_items(list(store.used_lead_ids())).values()
    assert sum("Beacon 4" in i.title for i in leads) == 1


def test_quiet_day_makes_no_filler(store, settings):
    settings.min_score = 11
    out = run_daily(settings, store, MockLLM(), fixture=DAILY, day=SUN)
    assert not store.list_posts() and all("skipped" in r["message"] for r in out["results"].values())


def test_topics_take_turns_and_news_fills_in(store, settings):
    pairs = [story("m", "Zed 2 is out", category="model_launch"), story("c", "Microsoft raises Copilot price", category="business"),
             story("q", "Qubit record set", topic="quantum"), story("n", "Schools test AI tutors", score=7)]
    store.upsert_items([i for i, _ in pairs])
    for _, t in pairs:
        store.save_triage(t)
    for day in range(4):
        run_daily(settings, store, MockLLM(), no_ingest=True, day=f"d{day}", slot="rotating-1")
    assert [p["kind"] for p in reversed(store.list_posts())] == ["model", "company", "quantum", "news"]


def test_a_topic_never_comes_twice_in_a_day(settings):
    pairs = [story("q", "Qubit record set", topic="quantum"), story("n", "Schools test AI tutors", score=7)]
    assert plan_slot("rotating-2", pairs, [], settings, kinds_today={"quantum"}).kind == "news"


def test_the_top_story_is_fresh_ai_news(settings):
    pairs = [story("old", "Older giant launch", age=3.5, score=10), story("q", "Qubit record", score=10, topic="quantum"),
             story("new", "Schools test AI tutors", score=7)]
    assert plan_slot("top", pairs, [], settings).lead.item.id == "new"
    assert plan_slot("top", pairs[:2], [], settings) is None


def test_company_topic_needs_a_big_company(settings):
    small = story("s", "Tiny startup raises money", category="business", score=9)
    big = story("b", "Microsoft raises Copilot price", category="business")
    assert plan_slot("rotating-1", [small], [], settings).kind == "news"
    assert plan_slot("rotating-1", [small, big], [], settings).lead.item.id == "b"


@pytest.mark.parametrize("a,b,same", [
    ("OpenAI releases Orion voice app for phones", "Orion voice app for phones is here, says OpenAI", True),
    ("Google cuts Gemini prices for students", "Google opens Gemini lab in Karachi", False),
])
def test_same_story_by_title(a, b, same):
    assert same_story(Story(*story("a", a)), Story(*story("b", b))) is same


def test_stale_unapproved_posts_expire_but_approved_ones_stay(store, settings):
    run(settings, store, TUE)
    run(settings, store, SUN)
    top, *rest = store.list_posts()
    store.set_status(top["id"], "approved")
    store.conn.execute("UPDATE posts SET created_at = ?", (days_ago_iso(5),))
    assert store.expire_stale(settings.expire_days) == len(rest) == 3
    assert store.get_post(top["id"])["status"] == "approved"
    assert store.get_post(rest[0]["id"])["status"] == "expired"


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
    run_daily(settings, store, MockLLM(), day=TUE, slot="top")
    (post,) = store.list_posts()
    assert post["lead_item_id"] == "solid"


def test_an_impossible_face_off_tries_other_tools_then_falls_back_to_news(store, settings):
    class Refuses(MockLLM):
        asked = []

        def complete_json(self, task, system, user, retries=1):
            if task == "draft" and '"kind": "comparison"' in user:
                self.asked.append(json.loads(user)["lead"]["id"])
                return {"not_comparable": True}
            return super().complete_json(task, system, user, retries)

    assert run(settings, store, SUN, Refuses())["face-off"]["post_id"]
    assert len(set(Refuses.asked)) == len(Refuses.asked) >= 1 and store.list_posts()[0]["kind"] != "comparison"


def test_a_story_that_fails_after_its_face_off_was_refused_ends_the_run(store, settings):
    class Broken(MockLLM):
        def complete_json(self, task, system, user, retries=1):
            if task == "draft":
                return {"not_comparable": True}
            return super().complete_json(task, system, user, retries)

    r = run(settings, store, SUN, Broken())["face-off"]
    assert not r.get("post_id") and "Drafting failed" in r["message"]


def test_unrelated_news_about_two_big_models_is_not_compared(settings):
    news = [story("g", "Google adds guardrails to Gemini", category="feature_update", product="Gemini", purpose="foundation model"),
            story("c", "Claude Opus 5.6 is out", category="model_launch", product="Claude Opus 5.6", purpose="foundation model"),
            story("c2", "Claude changes its billing", category="model_launch", product="Claude", purpose="foundation model")]
    assert plan_slot("face-off", news, [], settings) is None
    rival = story("r", "Zed 2 is out", category="model_launch", product="Zed 2", purpose="foundation model")
    plan = plan_slot("face-off", [*news, rival], [], settings)
    assert plan.kind == "comparison" and len(plan.stories()) == 2


@pytest.mark.parametrize("question,ok", [
    ("Which task would you hand to it first?", True), ("What would you build with it?", True),
    ("Would you pick speed or price?", True), ("Would you use it?", False), ("If it were free, would you switch?", False),
    ("Do you check your settings regularly?", False), ("Tell us below.", False)])
def test_the_closing_question_needs_a_real_answer(question, ok):
    post = Post(kind="news", headline="H", take="Wait a week.", caption=f"Acme did a thing. {question}", slides=[{"title": "t"}] * 3)
    assert ([f.code for f in verify.engagement_flags(post)] == []) is ok


@pytest.mark.parametrize("change,codes", [
    ({"headline": "Acme releases Zed 2"}, ["headline"]), ({"headline": "Acme dropped a new model"}, ["headline"]), ({"slides": [{"title": "Acme launches Zed"}] * 3}, ["headline"]),
    ({"take": "Small teams will win."}, ["take"]), ({"take": "I will wait.", "own_take": True}, []),
    ({"headline": "Your old Zed prompts still work"}, [])])
def test_press_release_headlines_and_forecasts_are_sent_back(change, codes):
    post = dict(kind="news", headline="H", take="Wait a week.", caption="What now?", slides=[{"title": "t"}] * 3) | change
    assert [f.code for f in verify.engagement_flags(Post(**post))] == codes


def test_a_missing_opinion_is_flagged():
    post = Post(kind="news", headline="H", caption="What now?", slides=[{"title": "t"}] * 3)
    assert [f.code for f in verify.engagement_flags(post)] == ["take"]


def test_unused_sources_and_glossary_words_are_dropped(settings):
    class Extra(MockLLM):
        def complete_json(self, *a, **k):
            return {"kind": "news", "headline": "Acme uses Git for quantum work", "caption": "ok?", "source_item_ids": ["a", "unused"],
                    "slides": [{"title": "t", "bullets": ["Plain words"], "sources": ["a"]}] * 3,
                    "glossary": [{"term": "Git data", "meaning": "m"}, {"term": "Benchmark", "meaning": "m"},
                                 {"term": "post-quantum cryptography", "meaning": "m"}]}

    post = draft_post(Extra(), Plan("news", Story(*story("a", "Acme"))), settings)
    assert post.all_source_ids() == ["a"] and [(t.term, t.meaning) for t in post.glossary] == [("Git data", "M")]
