"""The daily run: the top AI story plus rotating topics, with a tool face-off once a week.

Safe to run more than once a day. Filled slots are left alone, a rejected post is replaced,
and a slot with no story worth posting stays empty instead of being padded with filler.
"""

from __future__ import annotations

from datetime import date, datetime

from .config import WEEKDAYS, Settings
from .db import Store
from .graph import State, run_pipeline
from .llm import BaseLLM


def today() -> str:
    """The date on this computer, since "today's posts" means the reader's day and not UTC's."""
    return datetime.now().strftime("%Y-%m-%d")


def slots_for(day: str, settings: Settings) -> list[str]:
    slots = ["top"] + [f"rotating-{n}" for n in range(1, settings.posts_per_day)]
    if WEEKDAYS[date.fromisoformat(day).weekday()] == settings.face_off_day:
        slots[1:2] = ["face-off"]
    return slots


def run_daily(settings: Settings, store: Store, llm: BaseLLM, *, fixture: str | None = None,
              no_ingest: bool = False, day: str | None = None, slot: str | None = None) -> dict:
    """Returns {"day", "expired", "already", "results"}, with one pipeline result per slot attempted.
    `slot` makes only that one, whatever the day."""
    day = day or today()
    expired = store.expire_stale(settings.expire_days)
    filled = store.day_slots(day)
    todo = [s for s in ([slot] if slot else slots_for(day, settings)) if s not in filled]
    results: dict[str, State] = {}
    for n, name in enumerate(todo):
        first = n == 0  # news is fetched and sorted once, then shared by every slot
        results[name] = run_pipeline(settings, store, llm, slot=name, day=day, fixture=fixture,
                                     no_ingest=no_ingest or not first, no_triage=not first,
                                     read_articles=not fixture and not no_ingest)
        if results[name].get("busy"):
            break  # the other slots would only wait for the same model
    return {"day": day, "expired": expired, "already": sorted(filled), "results": results}
