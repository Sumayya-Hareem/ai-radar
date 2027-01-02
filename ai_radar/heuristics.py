"""Rule-based triage and drafting.

Used in two places: as a cheap pre-filter that spares LLM calls on non-AI news,
and as the engine behind MockLLM so the pipeline runs fully offline.
Everything produced here is built only from the input text, so it is grounded by construction.
"""

from __future__ import annotations

import re

_AI_RE = re.compile(
    r"\b(ai|llms?|gpt[-\w.]*|claude|gemini|llama|mistral|qwen|deepseek|openai|anthropic|deepmind|"
    r"hugging ?face|chatbots?|copilot|agents?|agentic|machine learning|artificial intelligence|neural|"
    r"language models?|generative|diffusion|transformers?|fine-?tun\w*|multimodal|embeddings?|"
    r"retrieval-augmented|inference|assistants?|models?|generation|benchmarks?|autocomplete)\b",
    re.I,
)
_BUSINESS = re.compile(r"\b(raises?|funding|valuation|acquir\w+|acquisition|ipo|invests?|investment)\b", re.I)
_RESEARCH = re.compile(r"\b(paper|study|researchers?|arxiv|dataset|survey)\b", re.I)
_LAUNCH = re.compile(
    r"\b(launch(?:es|ed)?|releas(?:es|ed)?|introduc(?:es|ed|ing)|announc(?:es|ed)|unveil(?:s|ed)?|"
    r"debuts?|open-?sources?|ships?)\b", re.I)
_MODEL = re.compile(r"\b(models?|llm)\b", re.I)
_TOOL = re.compile(r"\b(tool|app|agent|assistant|ide|plugin|sdk|api|platform|cli|extension)\b", re.I)
_UPDATE = re.compile(r"\b(updates?|adds?|added|new feature|now supports?|rolls? out)\b", re.I)

_PURPOSES = [
    (re.compile(r"\b(cod(e|ing)|developers?|ide|programming|pull requests?|autocomplete)\b", re.I), "coding assistant"),
    (re.compile(r"\b(images?|photos?|illustrations?|diffusion)\b", re.I), "image generation"),
    (re.compile(r"\bvideo\b", re.I), "video generation"),
    (re.compile(r"\b(voice|speech|audio|transcription)\b", re.I), "voice and speech"),
    (re.compile(r"\bsearch\b", re.I), "ai search"),
    (re.compile(r"\b(agents?|agentic)\b", re.I), "ai agents"),
    (re.compile(r"\b(gpus?|chips?|accelerators?|hardware)\b", re.I), "ai hardware"),
    (re.compile(r"\b(models?|llms?|language models?)\b", re.I), "foundation model"),
]
_KNOWN_PRODUCT = re.compile(
    r"\b(GPT-?[\w.]+|Claude(?: [A-Z][\w.]*)?|Gemini(?: [\w.]+)?|Llama ?[\w.]+|Mistral(?: [A-Z][\w.]*)?|"
    r"Qwen ?[\w.]+|DeepSeek[- ]?[\w.]*)")
_AFTER_VERB = re.compile(
    r"(?:releases?|launch(?:es)?|introduc(?:es|ing)|unveils?|announc(?:es|ing)|debuts?|ships?|"
    r"open-sources?|updates?)\s+((?:(?:[A-Z]|\d)[\w.\-]*(?:\s+|(?=[,.:;]|$))){1,3})")
_STOP_LEAD = {"introducing", "announcing", "launching", "meet", "new", "today", "how", "why", "what",
              "study", "review", "report", "analysis", "opinion", "researchers", "researcher"}


def ai_hits(text: str) -> int:
    return len({m.group(0).lower() for m in _AI_RE.finditer(text)})


def looks_ai(text: str) -> bool:
    """Cheap pre-filter: any AI vocabulary at all. The LLM makes the real call afterwards."""
    return ai_hits(text) > 0


_QUANTUM = re.compile(r"\b(quantum(?! leap)|qubits?)\b", re.I)


def is_quantum(text: str) -> bool:
    return bool(_QUANTUM.search(text))


def looks_relevant(text: str) -> bool:
    return looks_ai(text) or is_quantum(text)


# Plain-word meanings for terms a non-technical reader may not know. `verify` insists that a post
# using one of these explains it; the offline drafter uses the meanings directly.
JARGON = {
    "token": "A small chunk of text, often part of a word, that AI reads and writes.",
    "context window": "How much text an AI can keep in mind at one time.",
    "parameters": "The internal settings an AI adjusts as it learns.",
    "open-weight": "A model anyone can download and run themselves.",
    "fine-tuning": "Extra training that teaches a model one specific job.",
    "inference": "The moment an AI does its work and gives an answer.",
    "multimodal": "Able to work with more than text, such as images or sound.",
    "agentic": "Able to carry out several steps on its own to finish a task.",
    "benchmark": "A standard test used to compare AI systems.",
    "retrieval-augmented": "Looking things up in documents before answering.",
    "language model": "AI trained on lots of text so it can read and write.",
    "qubit": "The basic unit of a quantum computer, like a bit in a normal one.",
    "error correction": "Spotting and fixing the mistakes quantum computers make.",
    "pull request": "A proposed code change that teammates check before it goes in.",
    "API": "A way for one program to use another.",
}
_JARGON_RX = {t: re.compile(r"\b" + re.escape(t).replace(r"\-", "[- ]") + r"s?\b", 0 if t.isupper() else re.I)
              for t in JARGON}
_JARGON_RX["parameters"] = re.compile(r"\bparameters?\b", re.I)
_JARGON_RX["fine-tuning"] = re.compile(r"\bfine[- ]?tun(?:e|ed|ing)\b", re.I)


def jargon_in(text: str) -> list[str]:
    return [t for t, rx in _JARGON_RX.items() if rx.search(text)]


def guess_category(text: str) -> str:
    if _BUSINESS.search(text):
        return "business"
    launch = bool(_LAUNCH.search(text))
    if launch and _MODEL.search(text):
        return "model_launch"
    if launch and _TOOL.search(text):
        return "tool_launch"
    if _UPDATE.search(text):
        return "feature_update"
    if _RESEARCH.search(text):
        return "research"
    return "other"


def guess_product(title: str) -> str:
    m = _KNOWN_PRODUCT.search(title)
    if m:
        return m.group(0).strip()
    m = _AFTER_VERB.search(title)
    if m:
        return m.group(1).strip(" ,.:;")
    run: list[str] = []
    for tok in title.split():
        clean = tok.strip(",.:;()\"'")
        if clean and clean.lower() not in _STOP_LEAD and (clean[0].isupper() or any(c.isdigit() for c in clean)):
            run.append(clean)
        elif run:
            break
    return " ".join(run[:3])


def guess_purpose(title: str, summary: str, category: str) -> str:
    for text in (title, summary):
        for rx, label in _PURPOSES:
            if rx.search(text):
                return label
    return "research" if category == "research" else "general ai"


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def _clip(text: str, n: int) -> str:
    """Shorten at a word boundary (never mid-word)."""
    text = text.strip()
    if len(text) <= n:
        return text
    cut = text[: n - 1]
    space = cut.rfind(" ")
    if space > n * 0.6:
        cut = cut[:space]
    return cut.rstrip(" ,;:") + "…"


_FACT = re.compile(r"\$\d|\d+(?:\.\d+)?\s?(?:%|[KMB]\b|million|billion|lines|users|tokens)|\bfree\b", re.I)


def _key_fact(tool: dict) -> str:
    """The first sentence that carries a concrete figure (or says 'free'); grounded verbatim."""
    sents = split_sentences(tool["summary"])
    for sent in sents:
        if _FACT.search(sent):
            return _clip(sent, 90)
    return _clip(sents[0], 90) if sents else "Not stated"


def triage_dict(item: dict) -> dict:
    title, summary = item.get("title", ""), item.get("summary", "")
    text = f"{title} {summary}"
    hits = ai_hits(text)
    is_ai = hits >= 1
    category = guess_category(text) if is_ai else "other"
    product = guess_product(title) if is_ai and category != "research" else ""
    quantum = is_quantum(text)
    score = 0
    if quantum:
        score = min(10, 5 + (1 if re.search(r"\d", summary) else 0) + (2 if _LAUNCH.search(text) else 0))
    elif is_ai:
        score = min(4, hits)
        score += {"model_launch": 3, "tool_launch": 3, "feature_update": 2, "business": 1,
                  "research": 2, "other": 0}[category]
        score += 1 if re.search(r"\d", summary) else 0
        score += 1 if len(summary) > 300 else 0
        score += 1 if int(item.get("points", 0)) >= 100 else 0
        score = min(10, score)
    first = split_sentences(summary)[:1]
    return {
        "id": item["id"], "is_ai": is_ai and not quantum, "topic": "quantum" if quantum else "ai", "category": category, "product": product,
        "for_builders": is_ai and not quantum and category in ("model_launch", "tool_launch", "feature_update"),
        "purpose": ("research" if category == "research" else guess_purpose(title, summary, category)) if is_ai else "",
        "score": score, "one_liner": _clip(first[0] if first else title, 140),
    }


# ---- offline drafting -------------------------------------------------------
_CAT_LABEL = {"model_launch": "Model launch", "tool_launch": "Tool launch", "feature_update": "Feature update",
              "research": "Research", "business": "Industry news", "other": "News"}


def draft_dict(payload: dict) -> dict:
    """Template-based post built strictly from the supplied evidence."""
    post = _draft(payload)
    post["take"] = "The real test is whether it saves you time on your own work."
    text = " ".join([post["headline"], post["caption"]] + [
        x for s in post["slides"] for x in
        [s["title"], *s.get("bullets", []), *(c for r in (s.get("table") or {}).get("rows", []) for c in r)]])
    post["glossary"] = [{"term": t, "meaning": JARGON[t]} for t in jargon_in(text)[:4]]
    return post


def _draft(payload: dict) -> dict:
    lead, peers, kind = payload["lead"], payload.get("peers", []), payload["kind"]
    ids = [lead["id"], *[p["id"] for p in peers]]
    if kind == "comparison" and peers:
        return _comparison(lead, peers, ids)
    return _launch(lead, ids)


def _hashtags(purpose: str) -> list[str]:
    tag = "#" + re.sub(r"[^a-z0-9]", "", purpose.lower()) if purpose else ""
    return [t for t in ["#ai", "#machinelearning", tag] if len(t) > 1]


def _launch(lead: dict, ids: list[str]) -> dict:
    sents = split_sentences(lead["summary"]) or [lead["title"]]
    hook = _clip(f"What's new in {lead['product']}" if lead.get("product") else
                 "What's new today" if _LAUNCH.search(lead["title"]) else lead["title"], 70)
    slides = [
        {"title": hook, "sources": [lead["id"]],
         "bullets": [" · ".join(x for x in (lead.get("product"),
                                            _CAT_LABEL.get(lead.get("category", "other")), lead["source"]) if x)]},
        {"title": "What happened?", "bullets": [_clip(s, 180) for s in sents[:3]], "sources": [lead["id"]]},
    ]
    if len(sents) > 3:
        slides.append({"title": "Good to know", "bullets": [_clip(s, 180) for s in sents[3:6]],
                       "sources": [lead["id"]]})
    if len(slides) < 3:  # a post needs three slides
        facts = [f"Product: {lead['product']}" if lead.get("product") else "",
                 f"Type: {_CAT_LABEL.get(lead.get('category', 'other'), 'News')}",
                 f"Use case: {lead['purpose']}" if lead.get("purpose") else ""]
        slides.append({"title": "At a glance", "bullets": [f for f in facts if f], "sources": [lead["id"]]})
    return {
        "kind": "news", "headline": hook, "slides": slides,
        "caption": f"{lead['title']}. {_clip(lead.get('one_liner') or sents[0], 300)} "
                   "Sources are listed on the final slide. What do you make of this one?",
        "hashtags": _hashtags(lead.get("purpose", "")), "source_item_ids": ids,
    }


def _comparison(lead: dict, peers: list[dict], ids: list[str]) -> dict:
    tools = [lead, *peers]
    purpose = lead.get("purpose") or "AI tools"
    slides = [{"title": _clip(f"{purpose.title()}: {len(tools)} tools compared", 70),
               "bullets": ["What each vendor announced most recently"], "sources": ids}]
    for t in tools:
        sents = split_sentences(t["summary"]) or [t["title"]]
        slides.append({"title": _clip(t.get("product") or t["title"], 60),
                       "bullets": [_clip(s, 180) for s in sents[:2]], "sources": [t["id"]]})
    slides.append({
        "title": "Side by side", "sources": ids,
        "table": {"headers": ["Tool", "Key fact"],
                  "rows": [[_clip(t.get("product") or t["title"], 24), _key_fact(t)] for t in tools]},
    })
    return {
        "kind": "comparison", "headline": _clip(f"{purpose.title()}: what's new across {len(tools)} tools", 70),
        "slides": slides[:7],
        "caption": f"{len(tools)} {purpose} tools with recent announcements, summarized from their own sources "
                   "(see the final slide). Which one are you using today?",
        "hashtags": _hashtags(purpose), "source_item_ids": ids,
    }
