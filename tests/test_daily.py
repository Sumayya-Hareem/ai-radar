"""The daily run: slots, topic rotation, repeats, stale posts and plain-language checks."""

import json
import sqlite3

import pytest

from ai_radar import verify
from ai_radar.compare import ROTATION, Plan, Story, plan_slot, same_story
from ai_radar.config import parse_week
from ai_radar.daily import run_daily, slot_for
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


TUE, WED, SUN = "2027-01-05", "2027-01-06", "2027-01-10"


def run(settings, store, day, llm=None, **kw):
    return run_daily(settings, store, llm or MockLLM(), fixture=DAILY, day=day, **kw)["results"]


def test_the_week_has_one_post_on_each_of_four_days(store, settings):
    week = [f"2027-01-{d:02d}" for d in range(4, 11)]
    assert [slot_for(d, settings.posting_week) for d in week] == ["", "news", "", "news", "", "news", "face-off"]
    assert list(run(settings, store, TUE)) == ["news"] and list(run(settings, store, SUN)) == ["face-off"]
    news, face_off = reversed(store.list_posts())
    assert news["kind"] in ROTATION and face_off["kind"] == "comparison"
    assert news["flags"] == face_off["flags"] == [] and news["post"].take


def test_a_day_without_a_post_still_collects_news(store, settings):
    r = run(settings, store, WED)["collect"]
    assert not store.list_posts() and "No post is planned" in r["message"] and r["triage_stats"]["classified"]


def test_rerun_same_day_adds_nothing_but_replaces_a_rejected_post(store, settings):
    run(settings, store, TUE)
    assert run(settings, store, TUE) == {}
    (first,) = store.list_posts()
    store.set_status(first["id"], "rejected")
    again = store.get_post(run(settings, store, TUE)["news"]["post_id"])
    assert again["lead_item_id"] != first["lead_item_id"]


def test_the_same_news_from_two_sites_is_posted_once(store, settings):
    for day in range(1, 7):
        run(settings, store, f"d{day}", slot="news")
    leads = store.get_items(list(store.used_lead_ids())).values()
    assert sum("Beacon 4" in i.title for i in leads) == 1


@pytest.mark.parametrize("bad", ["tue", "tue:party", "someday:news", "tue:news, tuesday:news"])
def test_a_wrong_week_is_explained(bad):
    with pytest.raises(ValueError, match="POSTING_WEEK"):
        parse_week(bad)


def test_quiet_day_makes_no_filler(store, settings):
    settings.min_score = 11
    out = run_daily(settings, store, MockLLM(), fixture=DAILY, day=SUN)
    assert not store.list_posts() and all("no post today" in r["message"] for r in out["results"].values())


def test_news_days_take_turns_between_all_topics(store, settings):
    pairs = [story("n", "Court rules on AI art", score=9), story("m", "Zed 2 is out", category="model_launch"),
             story("c", "Microsoft raises Copilot price", category="business"), story("q", "Qubit record set", topic="quantum"),
             story("n2", "Schools test AI tutors", score=7)]
    store.upsert_items([i for i, _ in pairs])
    for _, t in pairs:
        store.save_triage(t)
    for day in range(5):
        run_daily(settings, store, MockLLM(), no_ingest=True, day=f"d{day}", slot="news")
    assert [p["kind"] for p in reversed(store.list_posts())] == ["news", "model", "company", "quantum", "news"]


def test_a_topic_without_a_fresh_strong_story_gives_up_its_turn(settings):
    pairs = [story("old", "Older giant launch", age=3.5, score=10, category="model_launch"),
             story("weak", "Qubit paper", score=4, topic="quantum"), story("new", "Schools test AI tutors", score=7)]
    plan = plan_slot("news", pairs, [], settings, last_used={"news": 9})
    assert (plan.kind, plan.lead.item.id) == ("news", "new")
    assert plan_slot("news", pairs[:2], [], settings) is None


def test_company_topic_needs_a_big_company(settings):
    used = {"news": 3, "model": 2}
    small = story("s", "Tiny startup raises money", category="business", score=9)
    big = story("b", "Microsoft raises Copilot price", category="business")
    assert plan_slot("news", [small], [], settings, last_used=used).kind == "news"
    assert plan_slot("news", [small, big], [], settings, last_used=used).lead.item.id == "b"


@pytest.mark.parametrize("a,b,same", [
    ("OpenAI releases Orion voice app for phones", "Orion voice app for phones is here, says OpenAI", True),
    ("Google cuts Gemini prices for students", "Google opens Gemini lab in Karachi", False),
])
def test_same_story_by_title(a, b, same):
    assert same_story(Story(*story("a", a)), Story(*story("b", b))) is same


def test_stale_unapproved_posts_expire_but_approved_ones_stay(store, settings):
    run(settings, store, TUE)
    run(settings, store, SUN)
    old, top = store.list_posts()
    store.set_status(top["id"], "approved")
    store.conn.execute("UPDATE posts SET created_at = ?", (days_ago_iso(5),))
    assert store.expire_stale(settings.expire_days) == 1
    assert store.get_post(top["id"])["status"] == "approved"
    assert store.get_post(old["id"])["status"] == "expired"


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
    run_daily(settings, store, MockLLM(), day=TUE)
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
