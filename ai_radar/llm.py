"""Pluggable LLM client. Every stage calls `complete_json(task, system, user)`.

`user` is always a JSON document holding the stage input, which keeps prompts
uniform and lets the offline MockLLM answer from the same payload.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

import requests

from .config import Settings

log = logging.getLogger("ai_radar.llm")


class LLMError(RuntimeError):
    pass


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

    def __init__(self, api_key: str, model: str, timeout: float = 120, max_retries: int = 4):
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set")
        self.api_key, self.model = api_key, model
        self.timeout, self.max_retries = timeout, max_retries

    def _complete(self, system: str, user: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        for attempt in range(self.max_retries + 1):
            resp = requests.post(url, headers=headers, json=body, timeout=self.timeout)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                try:
                    wait = float(resp.headers.get("Retry-After", ""))
                except ValueError:
                    wait = min(2 ** (attempt + 1) * 2, 30)
                log.warning("gemini HTTP %s, retrying in %.0fs", resp.status_code, wait)
                time.sleep(wait)
                continue
            if resp.status_code != 200:
                raise LLMError(f"Gemini HTTP {resp.status_code}: {resp.text[:300]}")
            return self._text(resp.json())
        raise LLMError("Gemini: retries exhausted")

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
        return GeminiLLM(settings.gemini_api_key, settings.gemini_model)
    if settings.provider == "ollama":
        return OllamaLLM(settings.ollama_host, settings.ollama_model)
    if settings.provider == "mock":
        return MockLLM()
    raise LLMError(f"unknown provider {settings.provider!r} (use mock, gemini or ollama)")
