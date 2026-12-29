import requests

from ai_radar import article
from ai_radar.ingest import item_id
from ai_radar.models import Item

PAGE = """<html><body><nav><p>Menu text that is long enough to look like a real paragraph</p></nav>
<p>A cookie notice that is long enough to look like a real paragraph too.</p>
<article><h1>T</h1><p>Beacon 4 costs <b>$15</b> per month &amp; works in 40 countries today.</p><p>Share</p>
<script>var x = "a script that should never be read as article text";</script>
<ul><li>It still makes mistakes when a task takes more than a few hours.</li></ul></article></body></html>"""


def _item(summary="Short."):
    return Item(id=item_id("https://x.example/a"), source="S", title="T", url="https://x.example/a",
                published="2026-12-28T00:00:00Z", summary=summary)


def test_extract_keeps_the_article_and_drops_the_rest():
    assert article.extract_text(PAGE) == ("Beacon 4 costs $15 per month & works in 40 countries today. "
                                          "It still makes mistakes when a task takes more than a few hours.")


def test_long_articles_are_cut_between_paragraphs():
    text = article.extract_text("<article>" + "".join(f"<p>{i} {'word ' * 100}end.</p>" for i in range(50)) + "</article>")
    assert len(text) <= article.MAX_CHARS and text.endswith("end.")


def test_a_blocked_site_falls_back_to_the_feed_summary(monkeypatch):
    def blocked(*a, **k):
        raise requests.ConnectionError("blocked")

    monkeypatch.setattr(article.requests, "get", blocked)
    assert article.enrich(_item()).summary == "Short."


def test_enrich_only_replaces_a_thinner_summary(monkeypatch):
    monkeypatch.setattr(article, "fetch_text", lambda url: "The whole article text.")
    assert article.enrich(_item()).summary == "The whole article text."
    assert article.enrich(_item("A feed summary longer than the article")).summary.startswith("A feed summary")
