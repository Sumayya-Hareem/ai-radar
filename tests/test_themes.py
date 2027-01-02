"""Slide colors and layout helpers."""

import pytest

from ai_radar import render
from ai_radar.daily import run_daily
from ai_radar.llm import MockLLM
from ai_radar.models import Post
from conftest import ROOT


def _contrast(a, b):
    def lum(c):
        ch = [v / 255 / 12.92 if v / 255 <= 0.03928 else ((v / 255 + 0.055) / 1.055) ** 2.4 for v in c]
        return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]

    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("t", render.THEMES, ids=lambda t: t.name)
def test_every_color_set_is_light_and_readable(t):
    assert min(t.bg) > 170
    for back in (t.bg, t.card):
        assert _contrast(t.ink, back) >= 7 and _contrast(t.accent, back) >= 4.5
    assert _contrast(t.soft, t.accent) >= 3  # large label on the closing card


def test_no_color_repeats_until_all_are_used():
    recent = []
    for _ in range(25):
        recent.insert(0, render.next_theme(recent))
    names = {t.name for t in render.THEMES}
    for i in range(len(recent) - len(names) + 1):
        assert set(recent[i:i + len(names)]) == names


def test_posts_get_different_backgrounds(store, settings):
    for day in ("2027-01-05", "2027-01-07", "2027-01-10"):
        run_daily(settings, store, MockLLM(), fixture=str(ROOT / "data/fixtures/daily_items.json"), day=day)
    themes = store.recent_themes()
    assert len(themes) == 3 == len(set(themes))


def test_older_posts_keep_one_color():
    post = Post(kind="news", headline="H", caption="c", slides=[{"title": "t"}] * 3)
    assert render.theme_for(post) is render.theme_for(post.model_copy())


@pytest.mark.parametrize("text,figure", [
    ("Free for teams of up to 5 people and costs $12 per person", "$12"),
    ("It finishes 71% of tasks, up from 58%", "71%"),
    ("Raised $1.5 billion last week", "$1.5 billion"),
    ("Stable for 9 minutes", "9 minutes"),
    ("Introducing GPT-6.2 and Claude Opus 5.6 in 2026", ""),
    ("Kestrel-7B is out", ""),
])
def test_key_figure(text, figure):
    assert render.key_figure(text) == figure


@pytest.mark.parametrize("kind", ["launch", "comparison", "news", "quantum", "company", "model"])
def test_every_kind_has_a_cover(kind):
    post = Post(kind=kind, headline="H", caption="c?", slides=[{"title": "A title", "bullets": ["Sub"]}] * 3)
    assert len(render.render_slides(post, {})) == 4


def test_key_figure_prefers_the_amount_with_a_currency():
    assert render.key_figure("Israel announced a NIS 250M ($75M) center.") == "$75M"
