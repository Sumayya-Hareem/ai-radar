"""Headless smoke test of the Streamlit review UI."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from ai_radar.config import Settings
from ai_radar.db import Store
from ai_radar.graph import run_pipeline
from ai_radar.llm import MockLLM
from conftest import FIXTURE, ROOT


def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "app.db"))
    monkeypatch.setenv("OUT_DIR", str(tmp_path / "out"))
    return Settings.from_env()


def test_app_empty_then_with_a_post(monkeypatch, tmp_path):
    settings = _env(monkeypatch, tmp_path)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert any("No posts yet" in h.value for h in app.header)

    store = Store(settings.db_path)
    run_pipeline(settings, store, MockLLM(), fixture=str(FIXTURE))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert any("Grounding check passed" in s.value for s in app.success)

    next(b for b in app.button if "Approve" in b.label).click().run()
    assert not app.exception
    assert Store(settings.db_path).list_posts()[0]["status"] == "approved"
