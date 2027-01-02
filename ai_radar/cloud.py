"""The unattended side: make the posts, ask for approval, and publish only what was approved.

Run by the GitHub Actions workflows in .github/workflows. The rule everything here protects:
a post reaches Instagram only after the repository owner approves that post, and only once.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Callable

from . import draft, verify
from .compare import Plan, Story
from .config import Settings
from .daily import run_daily
from .db import Store
from .github_review import HELP, PRACTICE
from .instagram import Instagram, InstagramError, to_jpegs
from .llm import BaseLLM, LLMError
from .models import Item, Post
from .render import render_post
from .util import from_iso, to_iso, utcnow

log = logging.getLogger("ai_radar.cloud")

REWRITE_TRIES = 12
KEEP_SLIDES_DAYS = 14


@dataclass
class Cloud:
    settings: Settings
    store: Store
    review: object  # GitHubReview, or anything with the same methods
    save: Callable[[], None]  # stores the database and slides safely
    image_base: str  # public address that the slides folder is served from
    instagram: Instagram | None = None  # None until the account is connected
    gap_hours: float = 20  # at most one post a day, with room for the hour to drift
    llm: BaseLLM | None = None  # writes the posts you ask to have rewritten

    # ---- morning: make posts and ask ---------------------------------------------------------------
    def make_posts(self, llm: BaseLLM, day: str | None = None) -> dict:
        if llm.name == "mock":
            raise RuntimeError("Demo mode writes made-up news, so it is not allowed here. Set the GEMINI_API_KEY secret.")
        waiting = {p["id"]: p for p in self._waiting()}
        out = run_daily(self.settings, self.store, llm, day=day)
        for pid, rec in waiting.items():
            if rec["issue"] and self.store.get_post(pid)["status"] == "expired":
                self.review.close(rec["issue"], "This was not approved in time, so I dropped it as old news.")
        self._tidy()
        for rec in self._waiting():
            to_jpegs(rec["out_dir"])
        self.save()  # the slides must be online before the review page shows them
        for rec in self._waiting():
            if not rec["issue"]:  # also catches a post whose page failed to open last time
                self.store.set_fields(rec["id"], issue=self.review.announce(rec))
                self.save()  # so a failure below cannot open a second page for the same post
            if not rec["shown_comment"]:
                self._show(rec["id"])
        self.save()
        return out

    def _show(self, pid: int, note: str = "") -> None:
        rec = self.store.get_post(pid)
        sources = list(self.store.get_items(rec["post"].all_source_ids()).values())
        shown = self.review.show(rec["issue"], rec, self._urls(rec), sources, self._caption(rec), note)
        self.store.set_fields(pid, shown_comment=shown)

    def send_practice(self) -> None:
        """Email the newest post again on a page of its own, to try out replying. No post is tied to that page."""
        rec = next(p for p in self.store.list_posts() if p["out_dir"] and self._urls(p))
        rec = {**rec, "headline": f"Practice: {rec['headline']}"}
        sources = list(self.store.get_items(rec["post"].all_source_ids()).values())
        number = self.review.announce(rec, PRACTICE)
        self.review.show(number, rec, self._urls(rec), sources, self._caption(rec),
                         "This is a practice email, so nothing will be posted.")

    def _waiting(self) -> list[dict]:
        return [p for p in reversed(self.store.list_posts()) if p["slot"] and p["status"] in ("draft", "flagged")]

    def _urls(self, rec: dict) -> list[str]:
        folder = Path(rec["out_dir"])
        return [f"{self.image_base}/{folder.name}/{f.name}" for f in sorted(folder.glob("slide_*.jpg"))]

    @staticmethod
    def _caption(rec: dict) -> str:
        post = rec["post"]
        return "\n\n".join(x for x in (post.caption.strip(), " ".join(post.hashtags)) if x)

    def _tidy(self) -> None:
        """Delete slides of finished posts after two weeks."""
        old = to_iso(utcnow() - timedelta(days=KEEP_SLIDES_DAYS))
        for p in self.store.list_posts():
            if p["status"] in ("published", "approved", "rejected", "expired") and p["created_at"] < old and p["out_dir"]:
                folder = Path(p["out_dir"])
                if folder.parent == Path(self.settings.out_dir):
                    shutil.rmtree(folder, ignore_errors=True)

    # ---- any time: read answers and publish --------------------------------------------------------
    def handle_answers(self) -> None:
        """Reads every open post, not just the one that triggered this run, so no answer can be missed."""
        self._settle_interrupted()
        tried = {p["id"]: p["rewrite_tries"] for p in self.store.list_posts()}
        for rec in reversed(self.store.list_posts()):
            if rec["issue"] and rec["status"] in ("draft", "flagged", "queued", "failed"):
                for cmd in self.review.commands(rec["issue"], rec["seen_comment"]):
                    self._apply(self.store.get_post(rec["id"]), cmd)
                    self.store.set_fields(rec["id"], seen_comment=cmd.comment_id)
        self._retry_rewrites(tried)
        self.save()
        self.publish_due()

    def _apply(self, rec: dict, cmd) -> None:
        pid, issue = rec["id"], rec["issue"]
        if rec["status"] in ("approved", "rejected"):
            return  # already settled by an earlier answer in this run
        if cmd.kind == "reject":
            self.store.set_status(pid, "rejected")
            self.review.close(issue, "Dropped. It will not be posted.")
        elif cmd.kind == "caption":
            post = rec["post"]
            post.caption, post.hashtags = cmd.text, []
            self.store.update_post(pid, post)
            self.review.reply(issue, f"Caption changed. It is now exactly:\n\n~~~text\n{cmd.text.replace('~~~', '')}\n~~~")
        elif cmd.kind == "rewrite":
            # A second request while one is waiting adds to it rather than replacing it.
            note = "\n".join(x for x in (rec["rewrite_note"], cmd.text) if x)
            self.store.set_fields(pid, rewrite_note=note, rewrite_tries=0)
            self._rewrite(self.store.get_post(pid))
        elif cmd.kind == "take":
            self._set_take(rec, " ".join(cmd.text.split()))
        elif cmd.kind in ("approve", "now") and rec["rewrite_note"]:
            self.review.reply(issue, "Not approved yet, because the rewrite you asked for is still waiting. "
                                     "I will show it here first. Reply `reject` to drop the post instead.")
        elif cmd.kind in ("approve", "now") and cmd.comment_id < rec["shown_comment"]:
            self.review.reply(issue, "You sent that approval before the new version was here, so I have not used it. "
                                     "Please look at the new slides and reply `approve` again.")
        elif cmd.kind in ("approve", "now"):
            if self.instagram is None:
                self.store.set_status(pid, "approved")
                self.review.close(issue, "Approved. Instagram is not connected yet, so I have not posted it. "
                                         "You can save the slides above and post them yourself.")
                return
            urgent = cmd.kind == "now"
            self.store.set_fields(pid, urgent=int(urgent))
            self.store.set_status(pid, "queued")
            wait = self._wait_hours()
            queue = [p for p in self.store.list_posts("queued") if p["id"] != pid]
            if not urgent and (wait > 0 or queue):
                self.review.reply(issue, f"Approved. Posts go out at least {self.gap_hours:g} hours apart, so this one is "
                                         "waiting its turn. Reply `approve now` to post it right away, or `reject` to stop it.")
        else:
            self.review.reply(issue, "I did not understand that, so nothing has changed. " + HELP)

    def _retry_rewrites(self, before: dict[int, int]) -> None:
        """Try again the rewrites an earlier run could not finish."""
        for rec in reversed(self.store.list_posts()):
            if (rec["issue"] and rec["rewrite_note"] and rec["status"] in ("draft", "flagged", "failed")
                    and rec["rewrite_tries"] == before.get(rec["id"])):
                if not self._rewrite(rec):
                    return  # the model is still busy; asking for the next post would only use up the free limit

    def _rewrite(self, rec: dict) -> bool:
        """Write the slides again from the same sources, following the owner's waiting note."""
        pid, issue, old, note = rec["id"], rec["issue"], rec["post"], rec["rewrite_note"]
        if rec["status"] == "queued":
            self.store.set_status(pid, "draft")  # the approval was for the earlier wording
        if self.llm is None:
            self.store.set_fields(pid, rewrite_note="")
            self.review.reply(issue, "I cannot rewrite it because the GEMINI_API_KEY secret is missing.")
            return False
        ids = {rec["lead_item_id"], *old.all_source_ids()}
        stories = {i.id: Story(i, t) for i, t in self.store.triaged_pairs(3650) if i.id in ids}
        lead = stories.pop(rec["lead_item_id"])
        plan = Plan(old.kind, lead, list(stories.values()))
        self.llm.fresh_start()
        try:
            post = draft.draft_post(self.llm, plan, self.settings, [f"The editor asks: {note}"], old)
        except (LLMError, draft.DraftError, draft.NotComparable) as exc:
            log.warning("rewrite of post %s failed: %s", pid, exc)
            self.review.reopen(issue)
            tries = rec["rewrite_tries"] + 1
            self.store.set_fields(pid, rewrite_tries=tries)
            if tries >= REWRITE_TRIES:
                self.store.set_fields(pid, rewrite_note="")
                self.review.reply(issue, "I could not rewrite it after several tries, so it has not changed and is not "
                                         "approved. Send the reply again to start over, or `reject` to drop the post.")
            elif tries == 1:
                self.review.reply(issue, "I could not rewrite it just now, so it has not changed and is not approved. "
                                         "Google's AI may be busy. I will keep trying by myself, so you do not need "
                                         "to send it again.")
            return False
        if old.own_take:
            post.take, post.own_take = old.take, True
        self._new_version(rec, post, [s.item for s in plan.stories()], "Rewritten.")
        self.store.set_fields(pid, rewrite_note="", rewrite_tries=0)
        return True

    def _set_take(self, rec: dict, line: str) -> None:
        post = rec["post"].model_copy(update={"take": line, "own_take": True})
        ids = [rec["lead_item_id"], *post.all_source_ids()]
        self._new_version(rec, post, list(self.store.get_items(ids).values()), "Your line is on the \"My take\" slide.")

    def _new_version(self, rec: dict, post: Post, items: list[Item], note: str) -> None:
        """Draw the slides again and show them. The new version needs an approval of its own."""
        pid, issue = rec["id"], rec["issue"]
        flags = [f.to_dict() for f in verify.verify_post(post, items)]
        post.theme = rec["post"].theme
        # A new folder gives the slides new addresses, so no phone shows the old pictures from memory.
        folder = Path(self.settings.out_dir) / f"{utcnow():%Y%m%d-%H%M%S}-rewrite-{pid}"
        render_post(post, {i.id: i for i in items}, folder, brand=self.settings.brand_name,
                    handle=self.settings.brand_handle, date_str=f"{utcnow():%d %b %Y}")
        to_jpegs(folder)
        self.store.replace_post(pid, post, flags, str(folder))
        self.save()
        self.review.reopen(issue)  # it may have been closed along with the comment
        self._show(pid, note)

    def _wait_hours(self) -> float:
        times = [p["published_at"] for p in self.store.list_posts("published") if p["published_at"]]
        if not times:
            return 0
        return self.gap_hours - (utcnow() - from_iso(max(times))).total_seconds() / 3600

    def publish_due(self) -> None:
        if self.instagram is None:
            return
        queue = [p for p in reversed(self.store.list_posts("queued"))]
        for rec in sorted(queue, key=lambda p: -p["urgent"]):  # oldest first, "approve now" ahead of the rest
            if rec["urgent"] or self._wait_hours() <= 0:
                self._publish(rec)

    def _publish(self, rec: dict) -> None:
        pid, issue = rec["id"], rec["issue"]
        try:
            box = self.instagram.prepare(self._urls(rec), self._caption(rec))
            # Saved before the one step that cannot be undone: if this run dies in the middle, the next
            # one asks Instagram what happened to this container instead of posting a second time.
            self.store.set_fields(pid, container=box)
            self.store.set_status(pid, "publishing")
            self.save()
            media = self.instagram.publish(box)
        except InstagramError as exc:
            if exc.unclear:
                log.warning("post %s: outcome unclear, checking next run", pid)
                self._settle(self.store.get_post(pid))
            else:
                self._failed(rec, str(exc))
            self.save()
            return
        self._published(rec, media)
        self.save()

    def _published(self, rec: dict, media: str) -> None:
        self.store.set_fields(rec["id"], media_id=media, published_at=to_iso(utcnow()))
        self.store.set_status(rec["id"], "published")
        link = self.instagram.link(media) if media else ""
        self.save()
        self.review.close(rec["issue"], f"Posted to Instagram. {link}".strip())

    def _failed(self, rec: dict, why: str) -> None:
        self.store.set_status(rec["id"], "failed")
        self.review.reopen(rec["issue"])
        self.review.reply(rec["issue"], f"Not posted. {why}\n\nReply `approve` to try again, or `reject` to drop it.")

    def _settle_interrupted(self) -> None:
        if self.instagram:
            for rec in self.store.list_posts("publishing"):
                self._settle(rec)

    def _settle(self, rec: dict) -> None:
        """Find out whether a post we lost track of went up. Until Instagram says, leave it alone."""
        try:
            state = self.instagram.status(rec["container"])
        except InstagramError as exc:
            log.warning("post %s still unclear: %s", rec["id"], exc)
            return
        if state == "PUBLISHED":
            self._published(rec, "")
        elif state in ("FINISHED", "ERROR", "EXPIRED"):
            self._failed(rec, "The connection dropped, and Instagram confirms the post did not go up.")
