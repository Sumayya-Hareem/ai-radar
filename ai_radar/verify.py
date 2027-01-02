"""Stage 5: grounding check. Catches the most common failure of generated news posts:
numbers and claims that are not in the sources.

The check is deliberately mechanical (no second LLM call): it is cheap, deterministic and
explainable. It cannot prove a post is true; it flags the risky parts for the human reviewer
and, for the serious ones, sends the draft back for one revision.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .heuristics import jargon_in
from .models import Item, Post

HYPE = re.compile(
    r"\b(revolutionary|game[- ]?chang\w*|insane|mind[- ]?blowing|unbelievable|crazy|groundbreaking|"
    r"jaw[- ]?dropping|best ever|killer)\b", re.I)
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
_NUM = re.compile(
    r"(?P<cur>[$€£])?(?P<num>\d[\d,]*(?:\.\d+)?)"
    r"(?P<suf>\s?(?:%|percent|[kKmMbB]\b|x\b|×|million|billion|trillion|thousand))?")
_YEAR = re.compile(r"(19|20)\d\d")


@dataclass
class Flag:
    code: str
    message: str
    revisable: bool  # True: worth sending back to the model for one fix

    def to_dict(self) -> dict:
        return asdict(self)


def _core(num: str) -> str:
    return num.replace(",", "")


def evidence_numbers(items: list[Item]) -> set[str]:
    text = " ".join(f"{i.title} {i.summary} {i.published[:10]}" for i in items)
    return {_core(m.group("num")) for m in _NUM.finditer(text)}


def numeric_claims(text: str) -> list[tuple[str, str]]:
    """Numbers that read as factual claims: decimals, %, currency, K/M/B/x suffixes, or integers > 10.
    Small bare integers and years are ignored so list counts ("3 tools") do not trigger false alarms."""
    claims = []
    for m in _NUM.finditer(text):
        core = _core(m.group("num"))
        is_year = bool(_YEAR.fullmatch(core)) and not m.group("suf") and not m.group("cur")
        if (m.group("cur") or m.group("suf") or "." in core
                or (core.isdigit() and int(core) > 10 and not is_year)):
            claims.append((m.group(0).strip(), core))
    return claims


def _slide_texts(post: Post) -> list[tuple[str, str]]:
    out = []
    for n, s in enumerate(post.slides, 1):
        parts = [s.title, *s.bullets]
        if s.table:
            parts += s.table.headers + [c for r in s.table.rows for c in r]
        out.append((f"slide {n}", " \n".join(parts)))
    out.append(("caption", post.caption))
    out.append(("headline", post.headline))
    out.append(("take", post.take))
    out += [("glossary", f"{t.term}: {t.meaning}") for t in post.glossary]
    return out


_PRESS_RELEASE = re.compile(r"\b(?:releases?d?|launch(?:es|ed)?|announce[sd]?|unveil(?:s|ed)?|introduc(?:es|ed|ing)|debut(?:s|ed)?|drop(?:s|ped)|rolls? out)\b", re.I)
_OPENER = r"(?:is|are|was|do|does|did|will|would|can|could|should|have|has|had)"
_YES_NO = re.compile(rf"^(?:[^?]*,\s*)?{_OPENER}\b(?![^?]*\bor\b)", re.I)


def closing_question(caption: str) -> str:
    """The question that ends the caption and the carousel, or ""."""
    last = re.split(r"(?<=[.!?])\s+", caption.strip())[-1]
    return last if last.endswith("?") else ""


def engagement_flags(post: Post) -> list[Flag]:
    """The page's own rules: an opinion on every post, and a question that starts a conversation."""
    flags = []
    question = closing_question(post.caption)
    if not question:
        flags.append(Flag("question", "The caption does not end with a question. Add one about the reader's own work or life.", True))
    elif _YES_NO.match(question):
        flags.append(Flag("question", f"The closing question can be answered with yes or no: '{question}' "
                                      "Start it with what, which, how, where or why.", True))
    for where, title in (("headline", post.headline), ("cover", post.slides[0].title)):
        if _PRESS_RELEASE.search(title):
            flags.append(Flag("headline", f"The {where} reads like a press release: '{title}' "
                                          "Say what it means for the reader, or lead with the strongest fact.", True))
    if not post.own_take and re.search(r"\bwill\b|'ll\b", post.take, re.I):
        flags.append(Flag("take", f"The take is a forecast: '{post.take}' Give advice or a judgement about today.", True))
    if not post.take.strip():
        flags.append(Flag("take", "The 'take' is missing. Add one line of opinion.", True))
    return flags


def plain_language_flags(post: Post) -> list[Flag]:
    """Would someone with no tech background follow this? Catches unexplained terms and very long points."""
    flags = []
    text = " \n".join(t for where, t in _slide_texts(post) if where != "glossary")
    explained = " \n".join(t.term for t in post.glossary)
    missing = [t for t in jargon_in(text) if t not in jargon_in(explained)]
    room = 4 - len(post.glossary)
    if missing:
        # The glossary holds four terms, so beyond that the only fix is a simpler word.
        fix = "Add them to 'glossary'" if len(missing) <= room else "Use everyday words instead"
        flags.append(Flag("jargon", f"Unexplained technical terms: {', '.join(missing)}. {fix}.", True))
    for n, s in enumerate(post.slides, 1):
        if any(len(b.split()) > 30 for b in s.bullets):
            flags.append(Flag("long_text", f"slide {n}: a point runs past 30 words. Split or shorten it.", True))
    return flags


def verify_post(post: Post, evidence: list[Item]) -> list[Flag]:
    flags: list[Flag] = []
    known = {i.id for i in evidence}
    ev_numbers = evidence_numbers(evidence)

    for where, text in _slide_texts(post):
        for shown, core in numeric_claims(text):
            if core not in ev_numbers:
                flags.append(Flag("ungrounded_number",
                                  f"{where}: '{shown}' does not appear in the source items. "
                                  "Remove it or replace it with a figure from the sources.", True))
        if HYPE.search(text):
            flags.append(Flag("tone", f"{where}: remove hype wording ('{HYPE.search(text).group(0)}').", True))
        if EMOJI.search(text):
            flags.append(Flag("tone", f"{where}: remove emojis; keep the tone professional.", True))

    if re.search(r"\btokens?\b", " ".join(f"{i.title} {i.summary}" for i in evidence), re.I):
        for where, text in _slide_texts(post):
            m = re.search(r"\d[\d,.]*[\s-]?(?:[km]|thousand|million|billion)?[\s-]words?\b", text, re.I)
            if m:
                flags.append(Flag("unit", f"{where}: '{m.group(0)}' should be in tokens, as the source says. "
                                          "Tokens are not words.", True))
    flags += plain_language_flags(post) + engagement_flags(post)

    used = post.all_source_ids()
    if not used:
        flags.append(Flag("no_sources", "The post cites no source items. Fill 'sources' on each slide.", True))
    for sid in used:
        if sid not in known:
            flags.append(Flag("unknown_source", f"'{sid}' is not one of the provided item ids.", True))
    for n, s in enumerate(post.slides, 1):
        if not s.sources and n > 1:
            flags.append(Flag("slide_without_source", f"slide {n} cites no source.", False))

    if len(post.caption) > 2200:
        flags.append(Flag("length", "Caption exceeds Instagram's 2,200 character limit.", True))
    if len(post.hashtags) > 15:
        flags.append(Flag("length", "Too many hashtags (keep it to 15 or fewer).", False))
    # de-duplicate identical messages
    seen, unique = set(), []
    for f in flags:
        if f.message not in seen:
            seen.add(f.message)
            unique.append(f)
    return unique
