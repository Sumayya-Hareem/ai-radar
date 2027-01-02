import json
from pathlib import Path

import pytest
from PIL import Image

from ai_radar import render, verify
from ai_radar.compare import plan_post
from ai_radar.draft import DraftError, draft_post
from ai_radar.graph import run_pipeline
from ai_radar.llm import MockLLM
from ai_radar.models import Item, Post
from conftest import FIXTURE, ScriptedLLM


def item(i="a1", title="Acme releases Foo", summary="Foo has a 200K token window and costs $20 per month."):
    return Item(id=i, source="S", title=title, url="https://x.example/a", published="2026-12-10T08:00:00Z",
                summary=summary)


def make_post(bullets, caption="Plain caption. Which one fits you?", sources=("a1",), table=None, title="What's new"):
    return Post.model_validate({
        "kind": "launch", "headline": "Foo is out", "caption": caption, "hashtags": ["ai", "#ml"], "take": "I would wait a week.",
        "source_item_ids": list(sources),
        "glossary": [{"term": "Token", "meaning": "A small chunk of text."},
                     {"term": "Context window", "meaning": "How much text it can keep in mind."},
                     {"term": "Benchmark", "meaning": "A standard test."}],
        "slides": [{"title": "Cover", "sources": list(sources)},
                   {"title": title, "bullets": bullets, "sources": list(sources), "table": table},
                   {"title": "End", "bullets": ["Done"], "sources": list(sources)}]})


# ---- verify ---------------------------------------------------------------------------------
def test_grounded_numbers_pass():
    flags = verify.verify_post(make_post(["A 200K token window", "From $20 per month", "3 key facts"]), [item()])
    assert flags == []


def test_invented_number_is_flagged_and_revisable():
    flags = verify.verify_post(make_post(["Scores 92% on the benchmark"]), [item()])
    (f,) = flags
    assert f.code == "ungrounded_number" and "92%" in f.message and f.revisable


@pytest.mark.parametrize("text", ["Launched in 2026", "Ships in 3 languages", "Version 2", "Top 5 tools"])
def test_years_and_small_counts_are_not_claims(text):
    assert verify.verify_post(make_post([text]), [item()]) == []


def test_publication_date_numbers_are_grounded():
    assert verify.verify_post(make_post(["Announced on 10 Dec"]), [item()]) == []


def test_tokens_are_not_reported_as_words():
    flags = verify.verify_post(make_post(["A 200K-word memory"]), [item()])
    assert [f.code for f in flags] == ["unit"]
    assert verify.verify_post(make_post(["A 200K token memory"]), [item()]) == []


def test_tone_flags():
    flags = verify.verify_post(make_post(["A game-changing release", "Looks great 🚀"]), [item()])
    assert [f.code for f in flags] == ["tone", "tone"] and all(f.revisable for f in flags)


def test_source_checks():
    unknown = verify.verify_post(make_post(["ok"], sources=("zzz",)), [item()])
    assert {f.code for f in unknown} == {"unknown_source"}
    assert "no_sources" in {f.code for f in verify.verify_post(make_post(["ok"], sources=()), [item()])}


def test_table_cells_are_checked_too():
    table = {"headers": ["Tool", "Price"], "rows": [["Foo", "$45"]]}
    flags = verify.verify_post(make_post(["ok"], table=table), [item()])
    assert any("$45" in f.message for f in flags)


# ---- render ---------------------------------------------------------------------------------
def test_render_writes_slides_caption_and_json(tmp_path):
    post = make_post(["One", "Two"])
    paths = render.render_post(post, {"a1": item()}, tmp_path / "p", brand="Brand", handle="@me", date_str="1 Jan")
    assert len(paths) == 6  # 3 slides + generated glossary, take and sources slides
    assert all(Image.open(p).size == (1080, 1350) for p in paths)
    assert (tmp_path / "p" / "caption.txt").read_text().strip().endswith("#ai #ml")
    assert Post.model_validate_json((tmp_path / "p" / "post.json").read_text()).headline == "Foo is out"


def test_render_survives_extreme_text(tmp_path):
    long = "supercalifragilistic" * 12
    table = {"headers": ["A", "B", "C"], "rows": [[long, "word " * 80, "x"]] * 5}
    post = make_post(["word " * 120, long, "short"], table=table, title="Title " * 40)
    post.slides[0].title = "Cover " * 60
    paths = render.render_post(post, {"a1": item(title="T " * 100)}, tmp_path)
    assert len(paths) == 6


def test_wrap_breaks_overlong_words():
    f = render.font("regular", 40)
    lines = render.wrap("x" * 200, f, 300)
    assert len(lines) > 1 and all(f.getlength(l) <= 300 for l in lines)


# ---- draft --------------------------------------------------------------------------------------
def test_draft_retries_then_raises_on_invalid_post(loaded, settings):
    plan = plan_post(loaded.triaged_pairs(45), set(), settings, "launch", None)

    class Bad(MockLLM):
        calls = 0

        def complete_json(self, *a, **k):
            Bad.calls += 1
            return {"kind": "launch"}  # missing everything else

    with pytest.raises(DraftError):
        draft_post(Bad(), plan, settings)
    assert Bad.calls == 2


# ---- graph, end to end --------------------------------------------------------------------------------
def test_pipeline_end_to_end_and_alternation(store, settings):
    r1 = run_pipeline(settings, store, MockLLM(), fixture=str(FIXTURE))
    assert r1["plan"].kind == "launch" and r1["flags"] == [] and r1["post_id"] == 1
    assert all(Path(f).exists() for f in r1["files"]) and len(r1["files"]) == 6
    r2 = run_pipeline(settings, store, MockLLM(), no_ingest=True)
    assert r2["plan"].kind == "comparison" and r2["post_id"] == 2
    assert store.list_posts()[0]["status"] == "draft"
    assert store.used_lead_ids() == {r1["plan"].lead.item.id, r2["plan"].lead.item.id}


def test_every_demo_post_is_grounded_by_construction(store, settings):
    for _ in range(4):
        r = run_pipeline(settings, store, MockLLM(), fixture=str(FIXTURE), no_ingest=bool(store.list_posts()))
        assert r.get("post_id") and r["flags"] == []


def test_nothing_eligible_ends_cleanly(store, settings):
    settings.min_score = 11
    r = run_pipeline(settings, store, MockLLM(), fixture=str(FIXTURE))
    assert r["plan"] is None and "No eligible story" in r["message"] and not store.list_posts()


def test_revise_loop_fixes_an_ungrounded_draft(store, settings):
    llm = ScriptedLLM()
    r = run_pipeline(settings, store, llm, fixture=str(FIXTURE), mode="launch")
    assert len(llm.draft_payloads) == 2 and r["attempt"] == 2
    feedback = llm.draft_payloads[1]["feedback"]
    assert any("92%" in m for m in feedback) and any("hype" in m for m in feedback)
    assert r["flags"] == [] and store.list_posts()[0]["status"] == "draft"


def test_revise_loop_is_bounded_and_flags_what_remains(store, settings):
    llm = ScriptedLLM(always_corrupt=True)
    r = run_pipeline(settings, store, llm, fixture=str(FIXTURE), mode="launch")
    assert len(llm.draft_payloads) == settings.max_revisions + 1  # no infinite loop
    assert r["post_id"] and r["flags"]
    assert store.get_post(r["post_id"])["status"] == "flagged"


def test_failed_drafting_ends_without_saving(store, settings):
    class Broken(MockLLM):
        def complete_json(self, task, *a, **k):
            return {"nope": 1} if task == "draft" else super().complete_json(task, *a, **k)

    r = run_pipeline(settings, store, Broken(), fixture=str(FIXTURE), mode="launch")
    assert "Drafting failed" in r["message"] and not r.get("post_id") and not store.list_posts()


def test_status_transitions(store, settings):
    r = run_pipeline(settings, store, MockLLM(), fixture=str(FIXTURE))
    store.set_status(r["post_id"], "approved")
    assert [p["id"] for p in store.list_posts("approved")] == [r["post_id"]]
    with pytest.raises(ValueError):
        store.set_status(r["post_id"], "nonsense")
