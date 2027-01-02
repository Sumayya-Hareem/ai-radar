"""The daily run: news is collected every day, and a post is made only on posting days, one at most.

Safe to run more than once a day. A finished post is left alone, a rejected one is replaced,
and a day with no story worth posting stays empty instead of being padded with filler.
"""

from __future__ import annotations

from datetime import date, datetime

from .config import WEEKDAYS, Settings, parse_week
from .db import Store
from .graph import State, run_pipeline
from .llm import BaseLLM


def today() -> str:
    """The date on this computer, since "today's post" means the reader's day and not UTC's."""
    return datetime.now().strftime("%Y-%m-%d")


def slot_for(day: str, week: str) -> str:
    """What is planned for a date: "news", "face-off", ..., or "" on a day without a post."""
    return parse_week(week).get(WEEKDAYS[date.fromisoformat(day).weekday()], "")


def run_daily(settings: Settings, store: Store, llm: BaseLLM, *, fixture: str | None = None,
              no_ingest: bool = False, day: str | None = None, slot: str | None = None) -> dict:
    """Returns {"day", "expired", "already", "results"}. `slot` overrides what the week plans for the day."""
    day = day or today()
    slot = slot or slot_for(day, settings.posting_week)
    expired = store.expire_stale(settings.expire_days)
    filled = store.day_slots(day)
    results: dict[str, State] = {}
    if not filled:
        # Without a slot this only collects and sorts the news, which the face-off later draws on.
        results[slot or "collect"] = run_pipeline(settings, store, llm, slot=slot, collect_only=not slot, day=day,
                                                  fixture=fixture, no_ingest=no_ingest,
                                                  read_articles=not fixture and not no_ingest)
    return {"day": day, "expired": expired, "already": sorted(filled), "results": results}
