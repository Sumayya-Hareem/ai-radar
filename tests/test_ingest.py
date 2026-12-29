from datetime import timedelta

from ai_radar import ingest
from ai_radar.util import from_iso, utcnow

RSS = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>t</title>
<item><title>Acme &amp; Co launch <b>Foo</b></title><link>https://a.example/p/1?utm_source=x#frag</link>
<description>&lt;p&gt;Foo is a new model.&lt;/p&gt;</description><pubDate>Mon, 07 Dec 2026 10:00:00 GMT</pubDate></item>
<item><title>Second</title><link>https://a.example/p/2/</link><description>Two</description></item>
<item><title></title><link>https://a.example/p/3</link></item>
</channel></rss>"""


def test_canonical_url_strips_tracking_and_fragment():
    a = ingest.canonical_url("HTTPS://Example.com/post/?utm_source=tw&id=7#top")
    assert a == "https://example.com/post?id=7"
    assert ingest.item_id("https://example.com/post?id=7") == ingest.item_id(
        "https://example.com/post/?utm_campaign=z&id=7#x")


def test_parse_feed_cleans_html_and_skips_untitled():
    items = ingest.parse_feed_content(RSS, "Feed A")
    assert [i.title for i in items] == ["Acme & Co launch Foo", "Second"]
    assert items[0].summary == "Foo is a new model."
    assert items[0].url == "https://a.example/p/1"
    assert items[0].published == "2026-12-07T10:00:00Z"
    assert abs(from_iso(items[1].published) - utcnow()) < timedelta(minutes=1)  # no date -> now


def test_parse_hn_falls_back_to_discussion_url():
    data = {"hits": [
        {"title": "Show HN: tool", "url": None, "objectID": "42", "points": 120, "created_at_i": 1765000000},
        {"title": "", "objectID": "1"},
    ]}
    (item,) = ingest.parse_hn(data, "HN")
    assert item.url == "https://news.ycombinator.com/item?id=42" and item.points == 120


class _Resp:
    def __init__(self, content=b"", status=200):
        self.content, self.status = content, status

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    def json(self):
        return {"hits": []}


class _Session:
    def __init__(self):
        self.headers = {}

    def get(self, url, **kw):
        if "broken" in url:
            raise ConnectionError("boom")
        return _Resp(RSS.encode())


def test_one_failing_feed_does_not_stop_the_run():
    feeds = [{"name": "Good", "type": "rss", "url": "https://good.example/rss"},
             {"name": "Bad", "type": "rss", "url": "https://broken.example/rss"}]
    items, errors = ingest.ingest_all(feeds, session=_Session())
    assert len(items) == 2 and set(errors) == {"Bad"} and "ConnectionError" in errors["Bad"]


def test_fixture_ages_are_relative_to_now(tmp_path):
    f = tmp_path / "f.json"
    f.write_text('[{"source":"S","title":"T","url":"https://x.example/a","age_hours":6,"summary":"s"}]')
    now = utcnow()
    (item,) = ingest.load_fixture(f, now=now)
    assert abs((now - from_iso(item.published)) - timedelta(hours=6)) < timedelta(seconds=2)


def test_store_dedupes_across_runs(store):
    items = ingest.parse_feed_content(RSS, "A")
    assert store.upsert_items(items) == 2
    assert store.upsert_items(items) == 0


def test_forum_posts_from_hacker_news_are_dropped():
    class Session:
        def get(self, url, **kw):
            r = _Resp()
            r.json = lambda: {"hits": [
                {"title": t, "url": u, "objectID": "1", "points": 200, "created_at_i": 1765000000}
                for t, u in [("Ask HN: Is AI good?", None), ("Show HN: My tool", "https://a.example/tool"),
                             ("Acme releases Foo", "https://a.example/foo")]]}
            return r

    got = ingest._fetch_one({"name": "HN", "type": "hn", "query": "AI"}, Session(), 5)
    assert [i.title for i in got] == ["Acme releases Foo"]
