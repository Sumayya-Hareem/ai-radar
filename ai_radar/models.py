"""Pydantic schemas shared by every pipeline stage."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

Category = Literal["model_launch", "tool_launch", "feature_update", "research", "business", "other"]
Topic = Literal["ai", "quantum"]
PostKind = Literal["launch", "comparison", "news", "quantum", "company", "model"]


class Item(BaseModel):
    """One news item pulled from a feed."""

    id: str
    source: str
    title: str
    url: str
    published: str  # UTC ISO string
    summary: str = ""
    points: int = 0  # popularity signal (e.g. Hacker News points)


class Triage(BaseModel):
    """The triage stage's judgement about one item."""

    item_id: str
    is_ai: bool
    topic: Topic = "ai"
    category: Category = "other"
    product: str = ""
    purpose: str = ""
    for_builders: bool | None = None  # does it matter to people who build things? None: judged before this existed
    score: int = Field(0, ge=0, le=10)
    one_liner: str = ""

    @field_validator("score", mode="before")
    @classmethod
    def _coerce_score(cls, v):
        try:
            return max(0, min(10, int(round(float(v)))))
        except (TypeError, ValueError):
            return 0

    @field_validator("category", mode="before")
    @classmethod
    def _coerce_category(cls, v):
        allowed = {"model_launch", "tool_launch", "feature_update", "research", "business", "other"}
        return v if v in allowed else "other"

    @field_validator("topic", mode="before")
    @classmethod
    def _coerce_topic(cls, v):
        return "quantum" if v == "quantum" else "ai"

    @field_validator("for_builders", mode="before")
    @classmethod
    def _coerce_builders(cls, v):
        return v if isinstance(v, bool) else None

    def suits_builders(self) -> bool:
        if self.for_builders is not None:
            return self.for_builders
        return self.category in ("model_launch", "tool_launch", "feature_update")

    @field_validator("product", "purpose", "one_liner", mode="before")
    @classmethod
    def _none_to_empty(cls, v):
        return "" if v is None else str(v).strip()


class Table(BaseModel):
    headers: list[str] = Field(min_length=2, max_length=4)
    rows: list[list[str]] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def _rectangular(self):
        n = len(self.headers)
        self.rows = [([str(c) for c in r] + [""] * n)[:n] for r in self.rows]
        return self


class Slide(BaseModel):
    title: str
    bullets: list[str] = Field(default_factory=list, max_length=4)
    table: Optional[Table] = None
    sources: list[str] = Field(default_factory=list)  # item ids the facts came from


class Term(BaseModel):
    """A technical word used in the post, explained for a reader with no tech background."""

    term: str
    meaning: str


class Post(BaseModel):
    kind: PostKind
    headline: str
    slides: list[Slide] = Field(min_length=3, max_length=7)  # Instagram takes 10; up to 3 are added when drawing
    take: str = ""  # the page's own opinion, one line on a slide of its own
    own_take: bool = False  # True when the owner wrote that line, so a rewrite must not change it
    caption: str
    hashtags: list[str] = Field(default_factory=list)
    glossary: list[Term] = Field(default_factory=list, max_length=4)
    source_item_ids: list[str] = Field(default_factory=list)
    theme: str = ""  # background color, a name from render.THEMES

    @field_validator("hashtags", mode="before")
    @classmethod
    def _hashtags(cls, v):
        tags = []
        for t in v or []:
            t = str(t).strip().replace(" ", "")
            if t:
                tags.append(t if t.startswith("#") else "#" + t)
        return tags

    def all_source_ids(self) -> list[str]:
        seen: list[str] = []
        for sid in [*self.source_item_ids, *(s for sl in self.slides for s in sl.sources)]:
            if sid not in seen:
                seen.append(sid)
        return seen
