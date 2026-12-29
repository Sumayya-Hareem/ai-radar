"""Read the chosen article itself. Feed summaries are often one line, too thin to explain a story from."""

from __future__ import annotations

import logging
from html.parser import HTMLParser

import requests

from .ingest import USER_AGENT, clean_html
from .models import Item

log = logging.getLogger("ai_radar.article")

MAX_BYTES = 3_000_000
MAX_CHARS = 6000
MIN_EVIDENCE = 200  # characters; less than this is a headline, not something to write a post from
_SKIP = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "button", "figure"}


class _Paragraphs(HTMLParser):
    """Collects paragraph and list text, separating what sits inside <article> or <main>."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip, self.main, self.buf = [], 0, None
        self.inside: list[str] = []
        self.anywhere: list[str] = []

    def _flush(self):
        text = clean_html("".join(self.buf or []))
        if len(text) >= 40:  # shorter pieces are mostly buttons, bylines and labels
            self.anywhere.append(text)
            if self.main:
                self.inside.append(text)
        self.buf = None

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP:
            self.skip.append(tag)
        elif tag in ("article", "main"):
            self.main += 1
        elif tag in ("p", "li") and not self.skip:
            if self.buf is not None:
                self._flush()
            self.buf = []

    def handle_endtag(self, tag):
        if tag in self.skip:
            while self.skip and self.skip.pop() != tag:
                pass
        elif tag in ("p", "li") and self.buf is not None:
            self._flush()
        elif tag in ("article", "main"):
            if self.buf is not None:
                self._flush()
            self.main = max(0, self.main - 1)

    def handle_data(self, data):
        if self.buf is not None and not self.skip:
            self.buf.append(data)


def extract_text(page: str) -> str:
    p = _Paragraphs()
    p.feed(page)
    p.close()
    parts = list(dict.fromkeys(p.inside or p.anywhere))
    out = ""
    for part in parts:  # whole paragraphs only, so no fact is cut in half
        if len(out) + len(part) > MAX_CHARS:
            break
        out = f"{out} {part}".strip()
    return out


def fetch_text(url: str, timeout: float = 20) -> str:
    """The article's text, or "" when the site blocks us, needs a subscription or is not a web page."""
    try:
        with requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout, stream=True) as resp:
            resp.raise_for_status()
            if "html" not in resp.headers.get("Content-Type", ""):
                return ""
            body = b""
            for chunk in resp.iter_content(65536):
                body += chunk
                if len(body) > MAX_BYTES:
                    break
            header_charset = "charset" in resp.headers.get("Content-Type", "").lower()
            return extract_text(body.decode((resp.encoding if header_charset else None) or "utf-8", "replace"))
    except (requests.RequestException, LookupError) as exc:
        log.warning("could not read %s (%s); using the feed summary", url, type(exc).__name__)
        return ""


def enrich(item: Item) -> Item:
    """The same item with the article text as its evidence, when that says more than the feed did."""
    text = fetch_text(item.url)
    return item.model_copy(update={"summary": text}) if len(text) > len(item.summary) else item
