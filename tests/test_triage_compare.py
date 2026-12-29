import json
from datetime import timedelta

import pytest

from ai_radar.compare import find_peers, plan_post, same_purpose, Story
from ai_radar.ingest import load_fixture
from ai_radar.llm import LLMError, MockLLM
from ai_radar.models import Triage
from ai_radar.triage import run_triage
from ai_radar.util import from_iso, utcnow
from conftest import FIXTURE


# ---- triage -------------------------------------------------------------------------------
class CountingLLM(MockLLM):
    def __init__(self):
        self.seen_titles = []

    def complete_json(self, task, system, user, retries=1):
        self.seen_titles += [i["title"] for i in json.loads(user)["items"]]
        return super().complete_json(task, system, user, retries)


def test_non_ai_items_never_reach_the_llm(store, settings):
    store.upsert_items(load_fixture(FIXTURE))
    llm = CountingLLM()
    stats = run_triage(store, llm, settings)
    assert stats["prefiltered"] == 2 and stats["classified"] == 8
    assert not any("bike lanes" in t or "Halo X" in t for t in llm.seen_titles)


def test_triage_is_incremental(store, settings):
    store.upsert_items(load_fixture(FIXTURE))
    run_triage(store, MockLLM(), settings)
    assert run_triage(store, MockLLM(), settings)["pending"] == 0


def test_missing_and_malformed_results_are_retried_next_run(store, settings):
    store.upsert_items(load_fixture(FIXTURE))

    class Partial(MockLLM):
        def complete_json(self, task, system, user, retries=1):
            first = json.loads(user)["items"][0]
            return {"results": [{"id": first["id"], "is_ai": True, "category": "nonsense", "score": "8.4"},
                                {"id": "not-an-id", "is_ai": True}, "garbage"]}

    stats = run_triage(store, Partial(), settings)
    assert stats["classified"] == 1 and stats["failed"] == 7
    saved = next(t for _, t in store.triaged_pairs(45) if t.is_ai)
    assert saved.score == 8 and saved.category == "other"  # coerced, not crashed
    assert run_triage(store, MockLLM(), settings)["pending"] == 7  # the failures come back


def test_llm_failure_in_one_batch_does_not_abort_the_rest(store, settings):
    store.upsert_items(load_fixture(FIXTURE))
    settings.triage_batch = 3

    class FailFirst(MockLLM):
        calls = 0

        def complete_json(self, task, system, user, retries=1):
            FailFirst.calls += 1
            if FailFirst.calls == 1:
                raise LLMError("rate limited")
            return super().complete_json(task, system, user, retries)

    stats = run_triage(store, FailFirst(), settings)
    assert stats["failed"] == 3 and stats["classified"] == 5


# ---- comparison planning ---------------------------------------------------------------------
@pytest.mark.parametrize("a,b,expected", [
    ("coding assistant", "coding agent", True),
    ("ai agents", "ai assistant", True),
    ("foundation model", "language model", False),
    ("foundation model", "model", True),
    ("image generation", "video generation", False),
    ("coding assistant", "research", False),
    ("", "coding assistant", False),
])
def test_same_purpose(a, b, expected):
    assert same_purpose(a, b) is expected


def test_first_auto_post_is_a_launch_then_a_comparison(loaded, settings):
    pairs = loaded.triaged_pairs(45)
    first = plan_post(pairs, set(), settings, "auto", None)
    assert first.kind == "launch" and first.lead.triage.product == "CodeForge 2"
    second = plan_post(pairs, {first.lead.item.id}, settings, "auto", "launch")
    assert second.kind == "comparison"
    products = {p.triage.product for p in second.peers}
    assert second.lead.triage.product not in products
    assert {"CodeForge 2", "TabSense", "CodeLens"} == products  # CodeLens is stale but still a valid peer


def test_stale_story_can_be_a_peer_but_never_the_lead(loaded, settings):
    pairs = loaded.triaged_pairs(45)
    codelens = next(i for i, t in pairs if t.product == "CodeLens")
    assert from_iso(codelens.published) < utcnow() - timedelta(days=settings.lookback_days)
    for mode in ("launch", "comparison", "auto"):
        plan = plan_post(pairs, set(), settings, mode, None)
        assert plan.lead.item.id != codelens.id


def test_comparison_mode_needs_peers(loaded, settings):
    pairs = [(i, t) for i, t in loaded.triaged_pairs(45) if t.purpose != "coding assistant"]
    assert plan_post(pairs, set(), settings, "comparison", None) is None
    assert plan_post(pairs, set(), settings, "launch", None) is not None


def test_nothing_eligible_returns_none(loaded, settings):
    settings.min_score = 11
    assert plan_post(loaded.triaged_pairs(45), set(), settings, "auto", None) is None


def test_peers_are_distinct_products(loaded, settings):
    pairs = loaded.triaged_pairs(45)
    lead = next(Story(i, t) for i, t in pairs if t.product == "CodeForge 2")
    pool = [Story(i, t) for i, t in pairs]
    dup = Story(lead.item.model_copy(update={"id": "dup"}), lead.triage.model_copy(update={"item_id": "dup"}))
    peers = find_peers(lead, [*pool, dup])
    assert len({p.triage.product for p in peers}) == len(peers) and lead.triage.product not in {
        p.triage.product for p in peers}


def test_triage_model_coerces_garbage():
    t = Triage.model_validate({"item_id": "x", "is_ai": True, "score": "99", "category": None,
                               "product": None})
    assert (t.score, t.category, t.product) == (10, "other", "")
