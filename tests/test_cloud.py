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

DAILY = str(ROOT / "data" / "fixtures" / "daily_items.json")


class RealLLM(MockLLM):
    name = "gemini"  # the cloud refuses the demo writer, so tests borrow a real one's name


class FakeReview:
    def __init__(self):
        self.pages, self.said, self.closed, self.answers, self.last_id = {}, [], set(), {}, 100

    def announce(self, rec, image_urls, sources, caption):
        n = len(self.pages) + 1
        self.pages[n] = {"rec": rec, "urls": image_urls, "caption": caption, "sources": sources}
        return n

    def update(self, number, rec, image_urls, sources, caption):
        self.pages[number] = {"rec": rec, "urls": image_urls, "caption": caption, "sources": sources}
        self.closed.discard(number)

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
    c.make_posts(RealLLM(), day="d1")
    return c


def test_each_post_gets_a_page_with_jpeg_slides(cloud):
    assert len(cloud.review.pages) == 2
    page = cloud.review.pages[1]
    assert len(page["urls"]) >= 4 and all(u.startswith("https://img.example/posts/") and u.endswith(".jpg") for u in page["urls"])
    folder = Path(page["rec"]["out_dir"])
    assert [f.name for f in sorted(folder.glob("slide_*"))] == [u.split("/")[-1] for u in page["urls"]]
    assert next(folder.glob("*.jpg")).read_bytes()[:2] == b"\xff\xd8"
    cloud.make_posts(RealLLM(), day="d1")  # the second morning run opens no duplicates
    assert len(cloud.review.pages) == 2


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
    cloud.make_posts(RealLLM(), day="d6")
    assert {1, 2} <= cloud.review.closed


def test_the_demo_writer_is_refused(settings, store):
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        Cloud(settings, store, FakeReview(), lambda: None, "x").make_posts(MockLLM())


@pytest.mark.parametrize("text,kind", [
    ("approve", "approve"), (" APPROVED. ", "approve"), ("yes", "approve"), ("approve now", "now"), ("Reject", "reject"),
    ("no", "reject"), ("Caption:  hi", "caption"), ("rewrite: shorter", "rewrite"), ("rewrite", "unknown"), ("do not approve", "unknown"), ("approve tomorrow", "unknown"), ("", "unknown")])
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


def test_outside_text_cannot_ping_people_or_break_the_page(cloud, monkeypatch):
    sent = {}
    monkeypatch.setattr("ai_radar.github_review.requests.request",
                        lambda m, u, **k: sent.update(k["json"]) or Resp({"number": 9}))
    page = cloud.review.pages[1]
    rec, src = dict(page["rec"], headline="Hi @someone"), page["sources"][0].model_copy(update={"title": "x](http://bad) @someone"})
    assert GitHubReview("me/radar", "t").announce(rec, ["u.jpg"], [src], "```\n@someone") == 9
    assert "@someone" not in sent["title"] and sent["assignees"] == ["me"]
    assert "@someone" not in sent["body"].replace("````text\n```\n@someone\n````", "") and "x](http" not in sent["body"]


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
    for name in ("LLM_PROVIDER", "POSTS_PER_DAY", "BRAND_NAME"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    s = Settings.from_env()
    assert (s.provider, s.posts_per_day, s.brand_name) == ("gemini", 2, "AI Radar") and s.demo_warning() == ""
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
