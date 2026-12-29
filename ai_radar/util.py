"""Small time helpers. All timestamps are stored as UTC ISO strings so they sort lexically."""

from datetime import datetime, timedelta, timezone

ISO = "%Y-%m-%dT%H:%M:%SZ"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def to_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime(ISO)


def from_iso(value: str) -> datetime:
    return datetime.strptime(value, ISO).replace(tzinfo=timezone.utc)


def days_ago_iso(days: float, now: datetime | None = None) -> str:
    return to_iso((now or utcnow()) - timedelta(days=days))
