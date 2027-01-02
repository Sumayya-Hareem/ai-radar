"""Phone approval and Instagram posting, against stand-ins. The rule under test: nothing is posted
unless the owner approved that post, and never twice."""

import json
import subprocess
from pathlib import Path

import pytest

from ai_radar import cloud as cloud_mod
from ai_radar import instagram as ig
from ai_radar.cloud import Cloud
from ai_radar.cloud_state import StateBranch
from ai_radar.config import Settings
from ai_radar.github_review import Command, GitHubReview, parse_command
from ai_radar.instagram import Instagram, InstagramError
from ai_radar.llm import MockLLM, ModelBusy
from ai_radar.util import days_ago_iso
from conftest import ROOT

DAYS = ("2027-01-05", "2027-01-10")  # a news day and a face-off day
DAILY = str(ROOT / "data" / "fixtures" / "daily_items.json")


class RealLLM(MockLLM):
    name = "gemini"  # the cloud refuses the demo writer, so tests borrow a real one's name


class FakeReview:
    def __init__(self):
        self.pages, self.said, self.closed, self.answers, self.last_id = {}, [], set(), {}, 100

    def announce(self, rec, label=""):
        self.opened = getattr(self, "opened", 0) + 1
        return self.opened

    def show(self, number, rec, image_urls, sources, caption, note=""):
        self.last_id += 1
        self.pages[number] = {"rec": rec, "urls": image_urls, "caption": caption, "sources": sources}
        return self.last_id

    def reopen(self, number):
        self.closed.discard(number)

    def answer(self, number, text):
        cmd = parse_command(text)
        self.last_id += 1
        cmd.comment_id = self.last_id
        self.answers.setdefault(number, []).append(cmd)

    def commands(self, number, after):
        return [c for c in self.answers.get(number, []) if c.comment_id > after]

    def reply(self, number, text):
        self.said.append((number, text))
        self.last_id += 1
        return self.last_id

    def close(self, number, text):
        self.reply(number, text)
        self.closed.add(number)


class FakeInstagram:
    def __init__(self):
        self.live, self.state, self.fail_prepare, self.drop = [], "FINISHED", "", None

    def prepare(self, urls, caption):
        if self.fail_prepare:
            raise InstagramError(self.fail_prepare)
        self.pending = (urls, caption)
        return "box1"

    def publish(self, box):
        if self.drop == "before":
            raise InstagramError("lost", unclear=True)
        self.live.append(self.pending)
        self.state = "PUBLISHED"
        if self.drop == "after":
            raise InstagramError("lost", unclear=True)
        return "media1"

    def status(self, box):
        if self.state is None:
            raise InstagramError("still down", unclear=True)
        return self.state

    def link(self, media):
        return "https://instagram.example/p/1"


@pytest.fixture
def cloud(settings, store, monkeypatch):
    real = cloud_mod.run_daily
    monkeypatch.setattr(cloud_mod, "run_daily", lambda *a, **k: real(*a, **k, fixture=DAILY))
    c = Cloud(settings, store, FakeReview(), lambda: None, "https://img.example/posts", FakeInstagram())
    for day in DAYS:
        c.make_posts(RealLLM(), day=day)
    return c


def test_each_post_gets_a_page_with_jpeg_slides(cloud):
    assert len(cloud.review.pages) == 2
    page = cloud.review.pages[1]
    assert len(page["urls"]) >= 4 and all(u.startswith("https://img.example/posts/") and u.endswith(".jpg") for u in page["urls"])
    folder = Path(page["rec"]["out_dir"])
    assert [f.name for f in sorted(folder.glob("slide_*"))] == [u.split("/")[-1] for u in page["urls"]]
    assert next(folder.glob("*.jpg")).read_bytes()[:2] == b"\xff\xd8"
    before = cloud.review.last_id
    cloud.make_posts(RealLLM(), day=DAYS[1])  # the second morning run opens no duplicates and sends no second email
    assert cloud.review.opened == 2 and cloud.review.last_id == before


def test_a_draft_that_could_not_be_sent_is_sent_next_time_on_the_same_page(settings, store, monkeypatch):
    real = cloud_mod.run_daily
    monkeypatch.setattr(cloud_mod, "run_daily", lambda *a, **k: real(*a, **k, fixture=DAILY))
    c = Cloud(settings, store, FakeReview(), lambda: None, "https://img.example/posts", FakeInstagram())
    show, c.review.show = c.review.show, lambda *a: 1 / 0
    with pytest.raises(ZeroDivisionError):
        c.make_posts(RealLLM(), day=DAYS[0])
    c.review.show = show
    c.make_posts(RealLLM(), day=DAYS[0])
    assert c.review.opened == 1 and set(c.review.pages) == {1}


def test_nothing_is_posted_without_an_approval(cloud):
    cloud.handle_answers()
    for text in ("don't approve yet", "looks nice", "approve? not sure", "caption: New words"):
        cloud.review.answer(1, text)
    cloud.handle_answers()
    assert cloud.instagram.live == []


def test_approve_posts_only_that_post_and_only_once(cloud):
    cloud.review.answer(2, "Approve!")
    cloud.handle_answers()
    cloud.handle_answers()
    ((urls, _),) = cloud.instagram.live
    assert urls == cloud.review.pages[2]["urls"] and cloud.review.closed == {2}
    statuses = {p["issue"]: p["status"] for p in cloud.store.list_posts()}
    assert statuses == {1: "draft", 2: "published"}


def test_a_new_caption_is_used_and_shown(cloud):
    cloud.review.answer(1, "caption: My own words\nand a second line")
    cloud.review.answer(1, "approve")
    cloud.handle_answers()
    assert cloud.instagram.live[0][1] == "My own words\nand a second line"


def test_reject_after_approve_in_the_same_batch_stops_it(cloud):
    cloud.review.answer(1, "approve")
    cloud.review.answer(1, "reject")
    cloud.handle_answers()
    assert cloud.instagram.live == [] and cloud.store.list_posts("rejected")


def test_second_post_waits_its_turn(cloud):
    cloud.review.answer(1, "approve")
    cloud.review.answer(2, "approve")
    cloud.handle_answers()
    assert len(cloud.instagram.live) == 1 and len(cloud.store.list_posts("queued")) == 1
    done = cloud.store.list_posts("published")[0]
    cloud.store.set_fields(done["id"], published_at=days_ago_iso(0.5))
    cloud.handle_answers()
    assert len(cloud.instagram.live) == 1  # one a day at most
    cloud.store.set_fields(done["id"], published_at=days_ago_iso(0.9))
    cloud.handle_answers()
    assert len(cloud.instagram.live) == 2


def test_approve_now_skips_the_wait(cloud):
    cloud.review.answer(1, "approve")
    cloud.handle_answers()
    cloud.review.answer(2, "approve now")
    cloud.handle_answers()
    assert len(cloud.instagram.live) == 2


@pytest.mark.parametrize("drop,live,status", [("after", 1, "published"), ("before", 0, "failed")])
def test_a_dropped_connection_asks_instagram_instead_of_posting_again(cloud, drop, live, status):
    cloud.instagram.drop = drop
    cloud.review.answer(1, "approve")
    cloud.handle_answers()
    cloud.instagram.drop = None
    cloud.handle_answers()
    assert len(cloud.instagram.live) == live and cloud.store.list_posts(status)


def test_a_run_that_dies_while_posting_never_posts_twice(cloud):
    cloud.instagram.drop, cloud.instagram.state = "after", None

    def publish(box):
        cloud.instagram.live.append("x")
        raise KeyboardInterrupt

    cloud.instagram.publish = publish
    cloud.review.answer(1, "approve")
    with pytest.raises(KeyboardInterrupt):
        cloud.handle_answers()
    cloud.handle_answers()  # Instagram cannot say yet, so nothing happens
    assert cloud.store.list_posts("publishing") and len(cloud.instagram.live) == 1
    cloud.instagram.state = "PUBLISHED"
    cloud.handle_answers()
    assert cloud.store.list_posts("published") and len(cloud.instagram.live) == 1


def test_a_failure_is_explained_and_can_be_retried(cloud):
    cloud.instagram.fail_prepare = "Slide too large"
    cloud.review.answer(1, "approve")
    cloud.handle_answers()
    cloud.handle_answers()  # no automatic retry
    assert sum("Slide too large" in t for _, t in cloud.review.said) == 1 and cloud.instagram.live == []
    cloud.instagram.fail_prepare = ""
    cloud.review.answer(1, "approve")
    cloud.handle_answers()
    assert len(cloud.instagram.live) == 1


def test_without_instagram_an_approval_posts_nothing_later_either(cloud):
    insta, cloud.instagram = cloud.instagram, None
    cloud.review.answer(1, "approve")
    cloud.handle_answers()
    assert cloud.store.list_posts("approved") and 1 in cloud.review.closed
    cloud.instagram = insta  # connecting the account must not release old approvals
    cloud.handle_answers()
    assert insta.live == []


def test_old_posts_expire_and_their_pages_close(cloud):
    cloud.store.conn.execute("UPDATE posts SET created_at = ?", (days_ago_iso(5),))
    cloud.make_posts(RealLLM(), day="2027-01-11")
    assert {1, 2} <= cloud.review.closed


def test_the_demo_writer_is_refused(settings, store):
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        Cloud(settings, store, FakeReview(), lambda: None, "x").make_posts(MockLLM())


@pytest.mark.parametrize("text,kind", [
    ("approve", "approve"), (" APPROVED. ", "approve"), ("yes", "approve"), ("approve now", "now"), ("Reject", "reject"),
    ("no", "reject"), ("Caption:  hi", "caption"), ("rewrite: shorter", "rewrite"), ("Take: I would wait", "take"), ("rewrite", "unknown"), ("do not approve", "unknown"), ("approve tomorrow", "unknown"), ("", "unknown")])
def test_parse_command(text, kind):
    assert parse_command(text).kind == kind


# ---- the real clients, with only the network replaced --------------------------------------------
class Resp:
    def __init__(self, body, status=200):
        self.body, self.status_code, self.content = body, status, b"x"

    def json(self):
        return self.body

    def raise_for_status(self):
        assert self.status_code < 400


def test_only_the_owners_comments_count(monkeypatch):
    def comment(i, who, body, kind="User"):
        return {"id": i, "user": {"login": who, "type": kind}, "body": body}

    rows = [comment(5, "stranger", "approve"), comment(6, "Me", "approve"), comment(7, "me", "reject"),
            comment(3, "me", "approve"), comment(8, "me", "approve", "Bot")]
    monkeypatch.setattr("ai_radar.github_review.requests.request", lambda *a, **k: Resp(rows))
    assert GitHubReview("me/radar", "t").commands(1, after=5) == [Command("approve", "", 6), Command("reject", "", 7)]


def test_the_draft_is_sent_as_a_comment_and_outside_text_cannot_ping_people(cloud, monkeypatch):
    sent = []
    monkeypatch.setattr("ai_radar.github_review.requests.request",
                        lambda m, u, **k: sent.append((u, k["json"])) or Resp({"number": 9, "id": 55}))
    page = cloud.review.pages[1]
    rec, src = dict(page["rec"], headline="Hi @someone"), page["sources"][0].model_copy(update={"title": "x](http://bad) @someone"})
    review = GitHubReview("me/radar", "t")
    assert review.announce(rec) == 9 and review.show(9, rec, ["https://a/u.jpg"], [src], "```\n@someone\n#ai") == 55
    (_, opened), (url, draft) = sent
    assert "@someone" not in opened["title"] and opened["assignees"] == ["me"]
    assert url.endswith("issues/9/comments") and draft["body"].startswith("@me ") and "![Slide 1](https://a/u.jpg)" in draft["body"]
    assert "@someone" not in draft["body"] and "x](http" not in draft["body"]


QUOTE = """

On Wed, Dec 30, 2026 at 7:50 AM github-actions[bot] <
***@***.***> wrote:

> *github-actions[bot]* left a comment (me/radar#1)
> New draft. Reply `approve`, `reject`, or `rewrite: what to change`.
>
> --
> Reply to this email directly or view it on GitHub
> Message ID: ***@***.***>
>
"""


@pytest.mark.parametrize("body,want", [
    ("approve" + QUOTE, Command("approve")),
    ("Approve\n\n-- \nSumayya\nDeveloper" + QUOTE, Command("approve")),
    ("reject\n\nSent from my iPhone" + QUOTE, Command("reject")),
    ("approve now" + QUOTE.replace("\n", "\r\n"), Command("now")),
    ("rewrite: say who pays,\nand drop slide 4" + QUOTE, Command("rewrite", "say who pays,\nand drop slide 4")),
    ("rewrite: please explain in the plain words slide what an app programming\ninterface is, simply" + QUOTE,
     Command("rewrite", "please explain in the plain words slide what an app programming interface is, simply")),
    # the Gmail phone app puts "wrote:" on a line of its own
    ("Approve\r\n\r\nOn Wed, 30 Dec 2026, 09:25 github-actions[bot], ***@***.***>\r\nwrote:\r\n\r\n> New draft.\r\n>\r\n",
     Command("approve")),
    # none of these is a yes
    (QUOTE, Command("unknown")),
    ("> approve", Command("unknown")),
    ("not yet" + QUOTE, Command("unknown")),
    ("approve" + QUOTE + "but fix slide 2 first", Command("unknown")),
    ("I am on holiday until Monday." + QUOTE, Command("unknown"))])
def test_an_email_reply_is_read_without_its_quote_and_signature(body, want):
    assert parse_command(body) == want


def test_approving_a_practice_email_posts_nothing(cloud, monkeypatch):
    cloud.send_practice()
    assert "Practice" in cloud.review.pages[3]["rec"]["headline"] and cloud.review.pages[3]["urls"]
    cloud.review.answer(3, "approve now")
    cloud.handle_answers()
    assert cloud.instagram.live == []
    sent = []

    def fake(method, url, **k):
        if method != "GET":
            sent.append(k["json"])
        rows = [{"number": 3}] if url.endswith("/issues") else [{"id": 1, "user": {"login": "me", "type": "User"}, "body": "approve"}]
        return Resp(rows if method == "GET" else {"id": 2})

    monkeypatch.setattr("ai_radar.github_review.requests.request", fake)
    GitHubReview("me/radar", "t").answer_practice()
    assert "read your reply as: approve" in sent[0]["body"] and sent[1] == {"state": "closed"}


def test_instagram_calls_follow_metas_steps(monkeypatch):
    calls = []

    def fake(method, url, headers, timeout, **kw):
        path, data = url.removeprefix(ig.API + "/"), kw.get("data") or kw.get("params")
        calls.append((method, path, data))
        assert headers["Authorization"] == "Bearer SECRET" and "SECRET" not in url + str(data)
        if path == "me/assigned_instagram_accounts":
            return Resp({"data": [{"id": "77", "username": "radar"}]})
        if data.get("fields") == "status_code":
            return Resp({"status_code": "FINISHED"})
        return Resp({"id": f"c{len(calls)}"})

    monkeypatch.setattr(ig.requests, "request", fake)
    insta = Instagram("SECRET", poll_seconds=0)
    box = insta.prepare(["https://a/1.jpg", "https://a/2.jpg"], "Hello")
    posts = [(p, d) for m, p, d in calls if m == "POST"]
    assert [d.get("image_url") for _, d in posts] == ["https://a/1.jpg", "https://a/2.jpg", None]
    assert posts[2][1]["media_type"] == "CAROUSEL" and posts[2][1]["children"].count(",") == 1
    assert not any("media_publish" in p for p, _ in posts)  # preparing is not publishing
    insta.publish(box)
    assert calls[-1] == ("POST", "77/media_publish", {"creation_id": box})


def test_instagram_errors_are_clear_and_never_show_the_token(monkeypatch):
    monkeypatch.setattr(ig.requests, "request", lambda *a, **k: Resp({"error": {"code": 190, "message": "bad SECRET"}}, 400))
    with pytest.raises(InstagramError, match="expired") as e:
        Instagram("SECRET").account()
    assert "SECRET" not in str(e.value) and not e.value.unclear


def test_a_refusal_logs_metas_codes_but_not_its_words(monkeypatch, caplog):
    error = {"code": 200, "error_subcode": 7, "type": "OAuthException", "message": "API access blocked. SECRET"}
    monkeypatch.setattr(ig.requests, "request", lambda *a, **k: Resp({"error": error}, 400))
    report = Instagram("SECRET").diagnose()
    assert len(report) == 5 and all("API access blocked" in line for line in report)
    assert "code 200, subcode 7" in caplog.text and "SECRET" not in caplog.text


def test_state_branch_round_trip_keeps_one_commit_and_refuses_to_overwrite(tmp_path):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)

    def machine(name):
        s = StateBranch(str(remote), tmp_path / name)
        s.load()
        return s

    a = machine("a")
    (a.folder / "x").write_text("1")
    a.save()
    a.save()
    b, late = machine("b"), machine("late")
    assert (b.folder / "x").read_text() == "1"
    (b.folder / "x").write_text("2")
    b.save()
    (late.folder / "x").write_text("3")
    with pytest.raises(RuntimeError):
        late.save()
    assert (machine("c").folder / "x").read_text() == "2"
    count = subprocess.run(["git", "-C", str(remote), "rev-list", "--count", "state"], capture_output=True, text=True)
    assert count.stdout.strip() == "1"


def test_state_branch_stops_when_the_remote_is_unreachable(tmp_path):
    with pytest.raises(RuntimeError):
        StateBranch(str(tmp_path / "missing.git"), tmp_path / "a").load()


# ---- settings ----------------------------------------------------------------------------------
def test_blank_settings_mean_default_and_a_key_alone_turns_gemini_on(monkeypatch):
    for name in ("LLM_PROVIDER", "POSTING_WEEK", "BRAND_NAME"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    s = Settings.from_env()
    assert (s.provider, s.posting_week, s.brand_name) == ("gemini", Settings.posting_week, "AI Radar") and s.demo_warning() == ""
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    assert "LLM_PROVIDER is set to mock" in Settings.from_env().demo_warning()


class Rewriter(RealLLM):
    def complete_json(self, task, system, user, retries=1):
        self.asked = json.loads(user)
        return dict(super().complete_json(task, system, user, retries), headline="Better headline")


def test_rewrite_uses_the_note_and_needs_a_new_approval(cloud):
    cloud.llm, before = Rewriter(), cloud.review.pages[1]
    cloud.review.answer(1, "approve")
    cloud.review.answer(1, "rewrite: say it affects some accounts only")
    cloud.review.closed.add(1)  # the "Close with comment" button
    cloud.handle_answers()
    after = cloud.review.pages[1]
    assert "some accounts only" in cloud.llm.asked["feedback"][0] and cloud.llm.asked["previous_draft"]
    assert after["rec"]["headline"] == "Better headline" and not set(after["urls"]) & set(before["urls"])
    assert after["rec"]["post"].theme == before["rec"]["post"].theme
    assert 1 not in cloud.review.closed
    assert cloud.instagram.live == []  # the earlier approval was for the earlier wording
    cloud.review.answer(1, "approve")
    cloud.handle_answers()
    assert cloud.instagram.live[0][0] == after["urls"]


def test_a_failed_rewrite_changes_nothing_and_cancels_the_approval(cloud):
    class Busy(RealLLM):
        def complete_json(self, *a, **k):
            raise ModelBusy("busy")

    cloud.llm, before = Busy(), cloud.review.pages[1]["urls"]
    cloud.review.answer(1, "approve")
    cloud.review.answer(1, "rewrite: shorter")
    cloud.handle_answers()
    assert cloud.review.pages[1]["urls"] == before and cloud.instagram.live == []
    assert "could not rewrite" in cloud.review.said[-1][1]


class BusyFirst(Rewriter):
    def __init__(self, failures):
        super().__init__()
        self.failures, self.calls = failures, 0

    def complete_json(self, *a, **k):
        self.calls += 1
        if self.calls <= self.failures:
            raise ModelBusy("busy")
        return super().complete_json(*a, **k)


def test_a_rewrite_that_met_a_busy_model_is_tried_again_by_itself(cloud):
    cloud.llm, before = BusyFirst(2), cloud.review.pages[1]["urls"]
    cloud.review.answer(1, "rewrite: shorter")
    cloud.handle_answers()
    assert cloud.llm.calls == 1  # once per run
    cloud.review.answer(1, "approve")  # must not post the wording they asked to change
    cloud.handle_answers()
    assert cloud.instagram.live == [] and cloud.review.pages[1]["urls"] == before
    cloud.handle_answers()
    assert cloud.review.pages[1]["urls"] != before and "shorter" in cloud.llm.asked["feedback"][0]
    cloud.handle_answers()
    assert cloud.llm.calls == 3 and cloud.instagram.live == []
    cloud.review.answer(1, "approve")
    cloud.handle_answers()
    assert cloud.instagram.live[0][0] == cloud.review.pages[1]["urls"]


def test_a_rewrite_gives_up_in_the_end(cloud):
    cloud.llm = BusyFirst(99)
    cloud.review.answer(1, "rewrite: shorter")
    for _ in range(12):
        cloud.handle_answers()
    assert cloud.llm.calls == cloud_mod.REWRITE_TRIES and len(cloud.review.said) == 2


def test_an_approval_sent_before_the_new_version_was_shown_is_not_used(cloud):
    cloud.llm = Rewriter()
    cloud.review.answer(1, "rewrite: shorter")
    cloud.review.answer(1, "approve")
    cloud.handle_answers()
    assert cloud.instagram.live == [] and "before the new version" in cloud.review.said[-1][1]


def test_my_own_take_replaces_the_drafted_one_and_survives_a_rewrite(cloud):
    cloud.llm, before = Rewriter(), cloud.review.pages[1]
    cloud.review.answer(1, "approve")
    cloud.review.answer(1, "take: I would wait\nfor the second version.")
    cloud.handle_answers()
    after = cloud.review.pages[1]
    assert after["rec"]["post"].take == "I would wait for the second version." and after["rec"]["post"].own_take
    assert not set(after["urls"]) & set(before["urls"]) and len(after["urls"]) == len(before["urls"])
    assert cloud.instagram.live == []  # the approval was for the earlier slides
    cloud.review.answer(1, "rewrite: shorter")
    cloud.handle_answers()
    post = cloud.review.pages[1]["rec"]["post"]
    assert post.headline == "Better headline" and post.take == "I would wait for the second version."
    cloud.review.answer(1, "approve")
    cloud.handle_answers()
    assert cloud.instagram.live[0][0] == cloud.review.pages[1]["urls"]
