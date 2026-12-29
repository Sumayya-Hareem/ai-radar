"""Pluggable LLM client. Every stage calls `complete_json(task, system, user)`.

`user` is always a JSON document holding the stage input, which keeps prompts
uniform and lets the offline MockLLM answer from the same payload.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from typing import Any

import requests

from .config import Settings

log = logging.getLogger("ai_radar.llm")


class LLMError(RuntimeError):
    pass


class ModelBusy(LLMError):
    """The model is overloaded, out of free quota or unreachable. Trying again later should work."""


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


def extract_json(text: str) -> Any:
    """Parse model output: plain JSON, fenced JSON, or JSON embedded in prose."""
    t = _FENCE.sub("", text.strip()).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start = t.find(open_c)
        if start == -1:
            continue
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == open_c:
                depth += 1
            elif ch == close_c:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[start:i + 1])
                    except json.JSONDecodeError:
                        break
    raise ValueError("no valid JSON found in model output")


class BaseLLM:
    name = "base"

    def fresh_start(self) -> None:
        """Forget that a model was busy. Only clients with backup models need this."""

    def _complete(self, system: str, user: str) -> str:
        raise NotImplementedError

    def complete_json(self, task: str, system: str, user: str, retries: int = 1) -> Any:
        prompt, last = user, None
        for _ in range(retries + 1):
            raw = self._complete(system, prompt)
            try:
                return extract_json(raw)
            except ValueError as exc:
                last = exc
                prompt = user + "\n\nYour previous reply was not valid JSON. Reply with ONLY one JSON value."
        raise LLMError(f"{self.name}: {task} returned invalid JSON ({last})")


class GeminiLLM(BaseLLM):
    """Gemini via REST. No sampling parameters are sent: current Gemini models reject them."""

    name = "gemini"

    def __init__(self, api_key: str, model: str, timeout: float = 90, max_retries: int = 2,
                 fallbacks: tuple[str, ...] = ()):
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set")
        self.api_key, self.timeout, self.max_retries = api_key, timeout, max_retries
        self.all_models = [model, *(m for m in fallbacks if m != model)]
        self.models = list(self.all_models)

    def fresh_start(self) -> None:
        self.models = list(self.all_models)

    @property
    def model(self) -> str:
        """The model in use. It moves down the list when one stays busy, and stays there for the run."""
        return self.models[0]

    def _complete(self, system: str, user: str) -> str:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        while True:
            try:
                return self._ask(self.model, body)
            except ModelBusy as exc:
                if len(self.models) == 1:
                    raise
                log.warning("%s; switching to %s", exc, self.models[1])
                self.models.pop(0)

    def _ask(self, model: str, body: dict) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        why, asked_wait = "", ""
        for attempt in range(self.max_retries + 1):
            if attempt:
                try:
                    wait = min(float(asked_wait), 60)
                except ValueError:
                    wait = min(2 ** attempt * 2, 30) + random.random()
                log.warning("%s: %s, retrying in %.0fs", model, why, wait)
                time.sleep(wait)
            asked_wait = ""
            try:
                resp = requests.post(url, headers=headers, json=body, timeout=self.timeout)
            except requests.RequestException as exc:  # a timeout or dropped connection is as temporary as a 503
                why = "no answer in time" if isinstance(exc, requests.Timeout) else "connection failed"
                continue
            if resp.status_code == 200:
                return self._text(resp.json())
            if resp.status_code == 404:  # Google has retired this model
                raise ModelBusy(f"{model} is not available")
            if resp.status_code not in (408, 429, 500, 502, 503, 504):
                raise LLMError(f"Gemini HTTP {resp.status_code}: {resp.text[:300]}")
            why = {429: "free limit reached", 503: "Google says it is overloaded"}.get(
                resp.status_code, f"HTTP {resp.status_code}")
            asked_wait = resp.headers.get("Retry-After", "")
        raise ModelBusy(f"{model}: {why}")

    @staticmethod
    def _text(data: dict) -> str:
        cands = data.get("candidates") or []
        if not cands:
            raise LLMError(f"Gemini returned no candidates: {data.get('promptFeedback')}")
        parts = cands[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if not text:
            raise LLMError(f"Gemini returned empty text (finishReason={cands[0].get('finishReason')})")
        return text


class OllamaLLM(BaseLLM):
    name = "ollama"

    def __init__(self, host: str, model: str, timeout: float = 300):
        self.host, self.model, self.timeout = host.rstrip("/"), model, timeout

    def _complete(self, system: str, user: str) -> str:
        try:
            resp = requests.post(
                f"{self.host}/api/chat", timeout=self.timeout,
                json={"model": self.model, "stream": False, "format": "json",
                      "options": {"temperature": 0.2},
                      "messages": [{"role": "system", "content": system},
                                   {"role": "user", "content": user}]},
            )
        except requests.RequestException as exc:
            raise LLMError(f"Ollama unreachable at {self.host}: {exc}") from exc
        if resp.status_code != 200:
            raise LLMError(f"Ollama HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json().get("message", {}).get("content", "")


class MockLLM(BaseLLM):
    """Deterministic offline stand-in. Answers from the JSON payload with rule-based heuristics,
    so the whole pipeline (and the test suite) runs with no key and no network."""

    name = "mock"

    def complete_json(self, task: str, system: str, user: str, retries: int = 1) -> Any:
        from . import heuristics  # local import avoids a cycle

        payload = json.loads(user)
        if task == "triage":
            return {"results": [heuristics.triage_dict(i) for i in payload["items"]]}
        if task == "draft":
            return heuristics.draft_dict(payload)
        raise LLMError(f"mock: unknown task {task!r}")


def make_llm(settings: Settings) -> BaseLLM:
    if settings.provider == "gemini":
        return GeminiLLM(settings.gemini_api_key, settings.gemini_model, fallbacks=settings.gemini_fallbacks)
    if settings.provider == "ollama":
        return OllamaLLM(settings.ollama_host, settings.ollama_model)
    if settings.provider == "mock":
        return MockLLM()
    raise LLMError(f"unknown provider {settings.provider!r} (use mock, gemini or ollama)")
