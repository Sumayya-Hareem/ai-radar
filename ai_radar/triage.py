"""Stage 2: decide which items are AI stories worth covering, and label them.

Cost control: items with no AI vocabulary are dropped by a free keyword pre-filter,
and the rest are classified in small batches, newest first, capped per run.
"""

from __future__ import annotations

import json
import logging

from pydantic import ValidationError

from . import heuristics
from .config import Settings
from .db import Store
from .llm import BaseLLM, LLMError, ModelBusy
from .models import Item, Triage

log = logging.getLogger("ai_radar.triage")

TRIAGE_SYSTEM = """You are the triage stage of an AI and quantum news pipeline. For each input item, decide whether it is worth covering and classify it.

Input: a JSON object {"items": [{"id", "source", "title", "summary", "points"}]}.
Output: a JSON object {"results": [{"id": str, "is_ai": bool, "topic": "ai" | "quantum", "category": str, "product": str, "purpose": str, "for_builders": bool, "score": int, "one_liner": str}]} with exactly one result per input item.

Rules:
- is_ai is true only when the story is mainly about AI/ML models, AI products or tools, AI research, or the AI industry.
- topic is "quantum" only when the story is mainly about quantum computing, networking or sensing (not the phrase "quantum leap"). Otherwise "ai". A purely quantum story has is_ai false.
- category is one of: model_launch, tool_launch, feature_update, research, business, other.
- product is the main named model/product/tool (for example "Claude Code"). Empty string if there is none.
- purpose is 1-3 lowercase words for what the product is used for. Prefer these canonical labels so same-purpose tools match: "foundation model", "coding assistant", "image generation", "video generation", "voice and speech", "ai search", "ai agents", "developer platform", "ai hardware", "research". Otherwise invent a short label in the same style.
- for_builders is true when the story changes something for people who build software, products or automations with AI: what they can use, what it costs, what it can do, what breaks, what is safe, or what the rules are. A launch, price change, outage, security problem, licence change or policy change usually counts. Funding, hiring, lawsuits, politics, chip factories and research with nothing to try yet do not, unless the text names a direct effect on builders.
- score is 0-10 for how likely someone who builds with AI would send this to a friend who does too: 0-3 noise, 4-5 minor, 6-7 solid, 8-10 major. Reward concrete, verifiable facts that change what they would do this week. For a quantum story, score instead how big the step is: 8-10 only for a verified milestone that would make general news, at most 7 for funding, partnerships, roadmaps and routine papers. Penalize vague or promotional text, year-end roundups, opinion pieces, tutorials and customer stories. Score at most 5 for light or funny stories with no practical effect. Score 0-3 for rumours, unproven accusations and forum questions or discussions.
- one_liner is at most 140 characters, factual, taken only from the item text. No hype."""


def _chunks(seq: list, n: int):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def run_triage(store: Store, llm: BaseLLM, settings: Settings) -> dict[str, int]:
    pending = store.untriaged(settings.compare_window_days, settings.max_triage)
    stats = {"pending": len(pending), "prefiltered": 0, "classified": 0, "failed": 0}

    to_llm: list[Item] = []
    for item in pending:
        if heuristics.looks_relevant(f"{item.title} {item.summary}"):
            to_llm.append(item)
        else:
            store.save_triage(Triage(item_id=item.id, is_ai=False, one_liner="no AI vocabulary"))
            stats["prefiltered"] += 1

    busy = False
    for batch in _chunks(to_llm, settings.triage_batch):
        if busy:  # every model is down, so do not wait through the same retries for each batch
            stats["failed"] += len(batch)
            continue
        payload = {"items": [
            {"id": i.id, "source": i.source, "title": i.title, "summary": i.summary[:600], "points": i.points}
            for i in batch]}
        try:
            data = llm.complete_json("triage", TRIAGE_SYSTEM, json.dumps(payload))
        except LLMError as exc:
            log.warning("triage batch failed: %s", exc)
            stats["failed"] += len(batch)
            busy = isinstance(exc, ModelBusy)
            continue
        results = data.get("results", []) if isinstance(data, dict) else data
        valid_ids, by_id = {i.id for i in batch}, {}
        for row in results if isinstance(results, list) else []:
            if not isinstance(row, dict):
                continue
            row = dict(row)
            row["item_id"] = row.pop("id", row.get("item_id"))
            try:
                t = Triage.model_validate(row)
            except ValidationError:
                continue
            if t.item_id in valid_ids:
                by_id[t.item_id] = t
        for item in batch:
            if item.id in by_id:
                store.save_triage(by_id[item.id])
                stats["classified"] += 1
            else:
                stats["failed"] += 1  # not saved, so the next run retries it
    log.info("triage: %s", stats)
    return stats
