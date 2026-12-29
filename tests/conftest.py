import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai_radar.config import Settings  # noqa: E402
from ai_radar.db import Store  # noqa: E402
from ai_radar.ingest import load_fixture  # noqa: E402
from ai_radar.llm import MockLLM  # noqa: E402
from ai_radar.triage import run_triage  # noqa: E402

FIXTURE = ROOT / "data" / "fixtures" / "sample_items.json"


@pytest.fixture
def settings(tmp_path):
    return Settings(provider="mock", db_path=tmp_path / "t.db", out_dir=tmp_path / "out", min_score=6)


@pytest.fixture
def store():
    return Store(":memory:")


@pytest.fixture
def loaded(store, settings):
    """A store with the demo items ingested and triaged by the offline mock."""
    store.upsert_items(load_fixture(FIXTURE))
    run_triage(store, MockLLM(), settings)
    return store


class ScriptedLLM(MockLLM):
    """Mock whose draft output can be corrupted, to exercise the verify -> revise loop."""

    name = "scripted"

    def __init__(self, corrupt_until_feedback=True, always_corrupt=False):
        self.corrupt_until_feedback = corrupt_until_feedback
        self.always_corrupt = always_corrupt
        self.draft_payloads = []

    def complete_json(self, task, system, user, retries=1):
        data = super().complete_json(task, system, user, retries)
        if task != "draft":
            return data
        payload = json.loads(user)
        self.draft_payloads.append(payload)
        if self.always_corrupt or (self.corrupt_until_feedback and not payload.get("feedback")):
            data["slides"][1]["bullets"].append("Resolved 92% of tasks, a groundbreaking result")
        return data
