"""Stage 1: pull items from RSS/Atom feeds and the Hacker News API, normalise and dedupe."""

from __future__ import annotations

import calendar
import hashlib
import html
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import feedparser
import requests
import yaml

from .models import Item
from .util import to_iso, utcnow

log = logging.getLogger("ai_radar.ingest")

USER_AGENT = "ai-radar/0.1 (+personal news digest)"
_TRACKING = re.compile(r"^(utm_|fbclid$|gclid$|mc_|ref$|ref_src$|source$)", re.I)
_TAGS = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_FORUM = re.compile(r"(ask|show|tell|launch) hn\b|poll:", re.I)


def canonical_url(url: str) -> str:
    """Strip tracking params and fragments so the same story dedupes across feeds."""
    parts = urlsplit(url.strip())
    query = [(k, v) for k, v in parse_qsl(parts.query) if not _TRACKING.match(k)]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, urlencode(query), ""))


def item_id(url: str) -> str:
    return hashlib.sha1(canonical_url(url).encode()).hexdigest()[:16]


def clean_html(text: str) -> str:
    return _WS.sub(" ", html.unescape(_TAGS.sub(" ", text or ""))).strip()


def parse_feed_content(content: bytes | str, source: str) -> list[Item]:
    parsed = feedparser.parse(content)
    items: list[Item] = []
    for e in parsed.entries:
        url, title = e.get("link"), clean_html(e.get("title", ""))
        if not url or not title:
            continue
        summary = e.get("summary") or e.get("description") or ""
        if not summary and e.get("content"):
            summary = e["content"][0].get("value", "")
        ts = e.get("published_parsed") or e.get("updated_parsed")
        published = datetime.fromtimestamp(calendar.timegm(ts), tz=timezone.utc) if ts else utcnow()
        items.append(Item(
            id=item_id(url), source=source, title=title, url=canonical_url(url),
            published=to_iso(published), summary=clean_html(summary)[:1500],
        ))
    return items


def parse_hn(data: dict, source: str) -> list[Item]:
    items: list[Item] = []
    for hit in data.get("hits", []):
        title = clean_html(hit.get("title") or "")
        url = hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID')}"
        if not title:
            continue
        published = datetime.fromtimestamp(hit.get("created_at_i") or 0, tz=timezone.utc)
        items.append(Item(
            id=item_id(url), source=source, title=title, url=canonical_url(url),
            published=to_iso(published), summary=clean_html(hit.get("story_text") or "")[:1500],
            points=int(hit.get("points") or 0),
        ))
    return items


def load_feeds(path: str | Path) -> list[dict]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return list(data.get("feeds", []))


def _fetch_one(feed: dict, session: requests.Session, timeout: float) -> list[Item]:
    if feed.get("type") == "hn":
        resp = session.get(
            "https://hn.algolia.com/api/v1/search_by_date",
            params={"query": feed["query"], "tags": "story",
                    "numericFilters": f"points>={feed.get('min_points', 50)}", "hitsPerPage": 30},
            timeout=timeout,
        )
        resp.raise_for_status()
        # Forum questions and self-promotion are not news, however many votes they get.
        return [i for i in parse_hn(resp.json(), feed["name"])
                if not _FORUM.match(i.title) and "news.ycombinator.com" not in i.url]
    resp = session.get(feed["url"], timeout=timeout)
    resp.raise_for_status()
    return parse_feed_content(resp.content, feed["name"])


def ingest_all(feeds: list[dict], session: requests.Session | None = None,
               timeout: float = 20) -> tuple[list[Item], dict[str, str]]:
    """Fetch every feed. One failing feed is recorded in `errors` and never stops the run."""
    session = session or requests.Session()
    session.headers.setdefault("User-Agent", USER_AGENT)
    items: list[Item] = []
    errors: dict[str, str] = {}
    for feed in feeds:
        try:
            got = _fetch_one(feed, session, timeout)
            log.info("%s: %d items", feed["name"], len(got))
            items.extend(got)
        except Exception as exc:  # network, parse, HTTP: all isolated per feed
            errors[feed["name"]] = f"{type(exc).__name__}: {exc}"[:200]
            log.warning("feed failed: %s (%s)", feed["name"], errors[feed["name"]])
    return items, errors


def load_fixture(path: str | Path, now: datetime | None = None) -> list[Item]:
    """Offline demo data. `age_hours` is converted to a real timestamp relative to now."""
    now = now or utcnow()
    items = []
    for row in json.loads(Path(path).read_text(encoding="utf-8")):
        published = now - timedelta(hours=float(row["age_hours"]))
        items.append(Item(
            id=item_id(row["url"]), source=row["source"], title=row["title"],
            url=canonical_url(row["url"]), published=to_iso(published),
            summary=row.get("summary", ""), points=int(row.get("points", 0)),
        ))
    return items
