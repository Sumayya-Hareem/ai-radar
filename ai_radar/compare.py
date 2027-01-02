"""Stage 3: choose the story to cover and find same-purpose peers for comparison posts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .config import Settings
from .models import Item, Triage
from .util import from_iso, utcnow

_SYNONYMS = {"agent": "assistant", "agents": "assistant", "tool": "assistant", "tools": "assistant",
             "copilot": "assistant", "generator": "generation", "generative": "generation"}
_DROP = {"ai", "and", "for", "of", "the", "a"}


@dataclass
class Story:
    item: Item
    triage: Triage


@dataclass
class Plan:
    kind: str  # a models.PostKind
    lead: Story
    peers: list[Story] = field(default_factory=list)

    def stories(self) -> list[Story]:
        return [self.lead, *self.peers]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def purpose_tokens(purpose: str) -> frozenset[str]:
    toks = []
    for t in _norm(purpose).split():
        t = _SYNONYMS.get(t, t)
        if len(t) > 3 and t.endswith("s"):
            t = t[:-1]
        if t not in _DROP:
            toks.append(t)
    return frozenset(toks)


def same_purpose(a: str, b: str) -> bool:
    ta, tb = purpose_tokens(a), purpose_tokens(b)
    if not ta or not tb:
        return False
    return ta <= tb or tb <= ta or len(ta & tb) / len(ta | tb) >= 0.5


def _rank(s: Story):
    return (s.triage.score, s.item.published)


def _same_product(a: str, b: str) -> bool:
    """"Claude" and "Claude Opus 5.6" are one product in two headlines, not two tools."""
    ta, tb = set(_norm(a).split()), set(_norm(b).split())
    return ta <= tb or tb <= ta


def find_peers(lead: Story, pool: list[Story], limit: int = 3, min_score: int = 4) -> list[Story]:
    """Other products with the same purpose, best first, one per product."""
    seen = [lead.triage.product]
    peers: list[Story] = []
    for s in sorted(pool, key=_rank, reverse=True):
        product = s.triage.product
        if (s.item.id == lead.item.id or not _norm(product) or any(_same_product(product, p) for p in seen) or not s.triage.is_ai
                or s.triage.score < min_score or not same_purpose(lead.triage.purpose, s.triage.purpose)):
            continue
        seen.append(product)
        peers.append(s)
        if len(peers) == limit:
            break
    return peers


# ---- daily run ---------------------------------------------------------------------------------
ROTATION = ("model", "company", "quantum")
_COMPANIES = re.compile(
    r"\b(openai|anthropic|google|deepmind|microsoft|meta|nvidia|apple|amazon|aws|ibm|xai|mistral|"
    r"samsung|intel|amd|deepseek|alibaba|hugging ?face|perplexity|cohere)\b", re.I)
_FILLER = {"the", "a", "an", "and", "or", "of", "for", "to", "in", "on", "with", "its", "it", "is", "at", "by", "from",
           "new", "says", "how", "why", "what", "ai", "launches", "launch", "releases", "release", "introduces",
           "introducing", "announces", "announcing", "unveils", "debuts", "model", "models"}


def _title_words(title: str) -> set[str]:
    return {w for w in _norm(title).split() if w not in _FILLER}


def same_story(a: Story, b: Story) -> bool:
    """The same news from two sites: overlapping titles, or the same product launched within a week."""
    if a.item.id == b.item.id:
        return True
    wa, wb = _title_words(a.item.title), _title_words(b.item.title)
    shared = len(wa & wb)
    if shared >= 3 and shared / min(len(wa), len(wb)) >= 0.6:
        return True
    pa, pb = _norm(a.triage.product), _norm(b.triage.product)
    launches = {"model_launch", "tool_launch"}
    near = abs(from_iso(a.item.published) - from_iso(b.item.published)) <= timedelta(days=7)
    return bool(pa) and pa == pb and near and {a.triage.category, b.triage.category} <= launches


def _is_company_news(s: Story) -> bool:
    return (s.triage.category in ("business", "feature_update", "tool_launch")
            and bool(_COMPANIES.search(f"{s.item.title} {s.triage.product} {s.item.source}")))


def plan_slot(slot: str, pairs: list[tuple[Item, Triage]], covered: list[tuple[Item, Triage]],
              settings: Settings, now: datetime | None = None, skip: set[str] | None = None,
              not_comparable: set[str] | None = None, last_used: dict[str, int] | None = None,
              kinds_today: set[str] | None = None) -> Plan | None:
    """Pick the story for one daily slot: "top", "rotating-N" or "face-off".

    `covered` holds the leads of recent posts; anything telling the same story is skipped.
    A rotating slot takes the topic that has waited longest and has real news today, and never the same
    topic twice in a day. If none has any, the next biggest AI story takes it. `last_used` holds the
    newest post id per topic.
    `not_comparable` holds leads whose sources turned out too thin for a face-off.
    """
    now = now or utcnow()
    done = [Story(i, t) for i, t in covered]
    stories = [Story(i, t) for i, t in pairs if i.id not in (skip or set())]

    def age(s: Story) -> float:
        return (now - from_iso(s.item.published)).total_seconds() / 86400

    def fresh(days: float, test) -> list[Story]:
        found = [s for s in stories if s.triage.score >= settings.min_score and age(s) <= days and test(s)
                 and not any(same_story(s, d) for d in done)]
        # One point per day of age, so today's solid story beats yesterday's slightly bigger one.
        return sorted(found, key=lambda s: (s.triage.score - max(0.0, age(s)), s.item.published), reverse=True)

    def is_ai(s: Story) -> bool:
        return s.triage.is_ai and s.triage.topic == "ai"

    if slot == "face-off":
        pool = [s for s in stories if is_ai(s)]
        for lead in fresh(settings.face_off_days, is_ai):
            # General models get news of every sort, so only launches of them can be set side by side.
            general = same_purpose(lead.triage.purpose, "foundation model")
            kinds = {"model_launch"} if general else {"model_launch", "tool_launch", "feature_update"}
            if lead.triage.product and lead.triage.category in kinds and lead.item.id not in (not_comparable or set()):
                peers = find_peers(lead, [s for s in pool if s.triage.category in kinds])
                if peers:
                    return Plan("comparison", lead, peers)
        return None
    tests = {"news": is_ai,
             "model": lambda s: is_ai(s) and s.triage.category == "model_launch",
             "company": lambda s: is_ai(s) and _is_company_news(s),
             "quantum": lambda s: s.triage.topic == "quantum"}
    turns = sorted((k for k in ROTATION if k not in (kinds_today or ())), key=lambda k: (last_used or {}).get(k, 0))
    for kind in ["news"] if slot == "top" else [*turns, "news"]:
        found = fresh(settings.lookback_days, tests[kind])
        if found:
            return Plan(kind, found[0])
    return None


def plan_post(pairs: list[tuple[Item, Triage]], used_lead_ids: set[str], settings: Settings,
              mode: str = "auto", last_kind: str | None = None,
              now: datetime | None = None) -> Plan | None:
    """Pick the lead story and decide launch vs comparison.

    mode="auto" alternates kinds (opposite of the last post) when both are possible, so the feed
    mixes launch explainers with comparisons. Returns None when nothing qualifies.
    """
    now = now or utcnow()
    fresh_after = now - timedelta(days=settings.lookback_days)
    stories = [Story(i, t) for i, t in pairs if t.is_ai]
    candidates = sorted(
        (s for s in stories
         if s.triage.score >= settings.min_score and s.item.id not in used_lead_ids
         and from_iso(s.item.published) >= fresh_after),
        key=_rank, reverse=True)
    if not candidates:
        return None

    def comparison() -> Plan | None:
        for lead in candidates:
            peers = find_peers(lead, stories)
            if peers:
                return Plan("comparison", lead, peers)
        return None

    def launch() -> Plan:
        return Plan("launch", candidates[0])

    if mode == "comparison":
        return comparison()
    if mode == "launch":
        return launch()
    if last_kind == "launch":
        return comparison() or launch()
    return launch()
