import json

import pytest

from ai_radar import llm
from ai_radar.config import Settings
from ai_radar.llm import BaseLLM, GeminiLLM, LLMError, MockLLM, extract_json, make_llm


@pytest.mark.parametrize("text,expected", [
    ('{"a": 1}', {"a": 1}),
    ('```json\n{"a": 1}\n```', {"a": 1}),
    ('Sure! Here you go: {"a": {"b": "}"}} hope that helps', {"a": {"b": "}"}}),
    ('[1, 2, 3]', [1, 2, 3]),
])
def test_extract_json(text, expected):
    assert extract_json(text) == expected


def test_extract_json_rejects_garbage():
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_complete_json_retries_once_with_a_reminder():
    class Flaky(BaseLLM):
        name = "flaky"

        def __init__(self):
            self.prompts = []

        def _complete(self, system, user):
            self.prompts.append(user)
            return "not json" if len(self.prompts) == 1 else '{"ok": true}'

    m = Flaky()
    assert m.complete_json("t", "sys", "{}") == {"ok": True}
    assert "not valid JSON" in m.prompts[1]


def test_complete_json_gives_up_with_llm_error():
    class Bad(BaseLLM):
        def _complete(self, system, user):
            return "nope"

    with pytest.raises(LLMError):
        Bad().complete_json("t", "s", "{}")


class _R:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body or {}, headers or {}
        self.text = json.dumps(self._body)

    def json(self):
        return self._body


def _ok(text):
    return _R(200, {"candidates": [{"content": {"parts": [{"text": text}]}}]})


def test_gemini_request_shape(monkeypatch):
    seen = {}

    def fake_post(url, headers, json, timeout):
        seen.update(url=url, headers=headers, body=json)
        return _ok('{"x": 1}')

    monkeypatch.setattr(llm.requests, "post", fake_post)
    out = GeminiLLM("SECRET", "gemini-3.8-flash").complete_json("t", "be brief", '{"q": 1}')
    assert out == {"x": 1}
    assert "gemini-3.8-flash:generateContent" in seen["url"]
    assert "SECRET" not in seen["url"] and seen["headers"]["x-goog-api-key"] == "SECRET"
    cfg = seen["body"]["generationConfig"]
    assert cfg == {"responseMimeType": "application/json"}  # no temperature/top_p/top_k: current Gemini rejects them
    assert seen["body"]["systemInstruction"]["parts"][0]["text"] == "be brief"


def test_gemini_retries_rate_limits_then_succeeds(monkeypatch):
    replies = [_R(429, headers={"Retry-After": "1"}), _R(503), _ok('{"ok": 1}')]
    sleeps = []
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: replies.pop(0))
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    assert GeminiLLM("k", "m").complete_json("t", "s", "{}") == {"ok": 1}
    assert sleeps[0] == 1.0 and len(sleeps) == 2


def test_gemini_http_error_is_an_llm_error(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: _R(400, {"error": "bad"}))
    with pytest.raises(LLMError, match="HTTP 400"):
        GeminiLLM("k", "m").complete_json("t", "s", "{}")


def test_gemini_requires_a_key():
    with pytest.raises(LLMError):
        make_llm(Settings(provider="gemini", gemini_api_key=""))


def test_make_llm_rejects_unknown_provider():
    with pytest.raises(LLMError):
        make_llm(Settings(provider="skynet"))


def _models(monkeypatch, answer):
    """Route each call through `answer(model)` and record which models were asked."""
    asked = []

    def post(url, **k):
        asked.append(url.split("/models/")[1].split(":")[0])
        r = answer(asked[-1])
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(llm.requests, "post", post)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    return asked


@pytest.mark.parametrize("trouble", [llm.requests.ReadTimeout("slow"), llm.requests.ConnectionError("cut"), _R(503), _R(429)])
def test_gemini_moves_to_the_next_model_and_stays_there(monkeypatch, trouble):
    asked = _models(monkeypatch, lambda m: trouble if m == "main" else _ok('{"ok": 1}'))
    g = GeminiLLM("k", "main", fallbacks=("spare",))
    assert g.complete_json("t", "s", "{}") == {"ok": 1} and asked == ["main"] * 3 + ["spare"]
    g.complete_json("t", "s", "{}")
    assert asked[4:] == ["spare"]


def test_a_retired_model_is_skipped_without_retries(monkeypatch):
    asked = _models(monkeypatch, lambda m: _R(404) if m == "main" else _ok('{"ok": 1}'))
    GeminiLLM("k", "main", fallbacks=("spare",)).complete_json("t", "s", "{}")
    assert asked == ["main", "spare"]


def test_a_bad_key_is_reported_at_once(monkeypatch):
    asked = _models(monkeypatch, lambda m: _R(403))
    with pytest.raises(LLMError, match="403"):
        GeminiLLM("k", "main", fallbacks=("spare",)).complete_json("t", "s", "{}")
    assert asked == ["main"]


def test_all_models_down_ends_the_daily_run_calmly_and_loses_nothing(monkeypatch, store, settings):
    from ai_radar.daily import run_daily
    from conftest import FIXTURE
    asked = _models(monkeypatch, lambda m: llm.requests.ReadTimeout("slow"))
    settings.triage_batch = 2
    out = run_daily(settings, store, GeminiLLM("k", "a", fallbacks=("b",)), fixture=str(FIXTURE), day="2027-01-05")
    assert list(out["results"]) == ["news"] and "did not answer" in out["results"]["news"]["message"]
    assert len(asked) == 6  # one round of tries, not one per batch
    assert run_daily(settings, store, MockLLM(), no_ingest=True, day="2027-01-05")["results"]["news"]["post_id"]


def test_a_failed_revision_keeps_the_flagged_draft(store, settings):
    from ai_radar.graph import run_pipeline
    from conftest import FIXTURE, ScriptedLLM

    class BusyOnRevision(ScriptedLLM):
        def complete_json(self, task, system, user, retries=1):
            if task == "draft" and self.draft_payloads:
                raise llm.ModelBusy("busy")
            return super().complete_json(task, system, user, retries)

    r = run_pipeline(settings, store, BusyOnRevision(), fixture=str(FIXTURE), mode="launch")
    assert r["post_id"] and store.get_post(r["post_id"])["status"] == "flagged"
