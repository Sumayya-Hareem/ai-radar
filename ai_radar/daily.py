"""The daily run: one top AI story plus rotating topics, ready for one review sitting.

Safe to run more than once a day. Filled slots are left alone, a rejected post is replaced,
and a slot with no story worth posting stays empty instead of being padded with filler.
"""

from __future__ import annotations

from datetime import datetime

from .config import Settings
from .db import Store
from .graph import State, run_pipeline
from .llm import BaseLLM


def today() -> str:
    """The date on this computer, since "today's posts" means the reader's day and not UTC's."""
    return datetime.now().strftime("%Y-%m-%d")


def slots(posts_per_day: int) -> list[str]:
    return ["top"] + [f"rotating-{n}" for n in range(1, posts_per_day)]


def run_daily(settings: Settings, store: Store, llm: BaseLLM, *, fixture: str | None = None,
              no_ingest: bool = False, day: str | None = None) -> dict:
    """Returns {"day", "expired", "already", "results"}, with one pipeline result per slot attempted."""
    day = day or today()
    expired = store.expire_stale(settings.expire_days)
    filled = store.day_slots(day)
    todo = [s for s in slots(settings.posts_per_day) if s not in filled]
    results: dict[str, State] = {}
    for n, slot in enumerate(todo):
        first = n == 0  # news is fetched and sorted once, then shared by every slot
        results[slot] = run_pipeline(settings, store, llm, slot=slot, day=day, fixture=fixture,
                                     no_ingest=no_ingest or not first, no_triage=not first,
                                     read_articles=not fixture and not no_ingest)
        if results[slot].get("busy"):
            break  # the other slots would only wait for the same model
    return {"day": day, "expired": expired, "already": sorted(filled), "results": results}
