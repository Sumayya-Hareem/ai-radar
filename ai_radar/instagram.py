"""Publish a carousel to your own Instagram account through Meta's official API.

Meta fetches the slides itself, so they must be JPEGs at public web addresses. Publishing takes two
steps: `prepare` uploads everything and is harmless, and only `publish` makes the post visible.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import requests
from PIL import Image

log = logging.getLogger("ai_radar.instagram")

API = "https://graph.facebook.com/v26.0"
CAPTION_LIMIT = 2200
MAX_SLIDES = 10


class InstagramError(RuntimeError):
    """Something went wrong and nothing was posted, unless `unclear` says we cannot be sure."""

    def __init__(self, message: str, unclear: bool = False):
        super().__init__(message)
        self.unclear = unclear


def to_jpegs(folder: str | Path) -> list[Path]:
    """Convert the PNG slides to JPEG, the only image format the API takes."""
    out = []
    for png in sorted(Path(folder).glob("slide_*.png")):
        jpg = png.with_suffix(".jpg")
        with Image.open(png) as im:
            im.convert("RGB").save(jpg, quality=93, subsampling=0)
        png.unlink()
        out.append(jpg)
    return out or sorted(Path(folder).glob("slide_*.jpg"))


@dataclass
class Instagram:
    token: str
    username: str = ""  # only needed when the token covers several accounts
    api: str = API
    poll_seconds: float = 10
    poll_limit: int = 30
    _account: dict | None = None

    def _call(self, method: str, path: str, **params) -> dict:
        # The token travels in a header, never in the address, so it cannot leak through an error message.
        where = {"params": params} if method == "GET" else {"data": params}
        try:
            r = requests.request(method, f"{self.api}/{path}", timeout=60,
                                 headers={"Authorization": f"Bearer {self.token}"}, **where)
        except requests.RequestException as exc:
            raise InstagramError(f"Could not reach Instagram ({type(exc).__name__}).", unclear=True) from None
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.status_code >= 400 or "error" in body:
            err = body.get("error") or {}
            text = err.get("error_user_msg") or err.get("message") or f"HTTP {r.status_code}"
            if err.get("code") == 190:
                text = "The access token has expired or was cancelled. Make a new one and update the INSTAGRAM_TOKEN secret."
            # Meta's codes, for finding the cause. Logs are public, so nothing else from the answer goes in.
            log.warning("Meta refused %s %s: HTTP %s, code %s, subcode %s, type %s, trace %s", method,
                        path.split("/")[-1], r.status_code, err.get("code"), err.get("error_subcode"),
                        err.get("type"), err.get("fbtrace_id"))
            raise InstagramError(text, unclear=r.status_code >= 500)
        return body

    def account(self) -> dict:
        """{"id", "username"} of the account this token posts to."""
        if self._account is None:
            found = self._call("GET", "me/assigned_instagram_accounts", fields="id,username").get("data", [])
            wanted = self.username.lstrip("@").lower()
            if wanted:
                found = [a for a in found if a.get("username", "").lower() == wanted]
            if len(found) != 1:
                raise InstagramError("This token covers no matching Instagram account." if not found else
                                     "This token covers several accounts. Set INSTAGRAM_USERNAME to choose one.")
            self._account = found[0]
        return self._account

    def diagnose(self) -> list[str]:
        """Try one harmless read at each level, to show whether the token, the app or the account is refused."""
        def account_read():
            return self._call("GET", f"{self.account()['id']}", fields="id")

        out = []
        for name, read in (("token", lambda: self._call("GET", "me", fields="id")),
                           ("permissions", lambda: self._call("GET", "me/permissions")),
                           ("app", lambda: self._call("GET", "app", fields="id")),
                           ("account list", self.account), ("account", account_read)):
            try:
                read()
                out.append(f"{name}: ok")
            except InstagramError as exc:
                out.append(f"{name}: {exc}")
        return out

    def prepare(self, image_urls: list[str], caption: str) -> str:
        """Hand Meta the slides and caption. Returns the container id. Nothing is visible yet."""
        if not 2 <= len(image_urls) <= MAX_SLIDES:
            raise InstagramError(f"A carousel needs 2 to {MAX_SLIDES} slides, not {len(image_urls)}.")
        if len(caption) > CAPTION_LIMIT:
            raise InstagramError(f"The caption is longer than {CAPTION_LIMIT} characters.")
        me = self.account()["id"]
        try:
            children = [self._call("POST", f"{me}/media", image_url=u, is_carousel_item="true")["id"] for u in image_urls]
            for child in children:
                self._wait(child)
            box = self._call("POST", f"{me}/media", media_type="CAROUSEL", children=",".join(children), caption=caption)["id"]
            self._wait(box)
        except InstagramError as exc:
            exc.unclear = False  # nothing can be public before `publish`
            raise
        return box

    def status(self, container: str) -> str:
        return self._call("GET", container, fields="status_code").get("status_code", "")

    def _wait(self, container: str) -> None:
        for _ in range(self.poll_limit):
            state = self.status(container)
            if state == "FINISHED":
                return
            if state in ("ERROR", "EXPIRED"):
                raise InstagramError(f"Instagram could not process a slide ({state.lower()}).")
            time.sleep(self.poll_seconds)
        raise InstagramError("Instagram took too long to process the slides.")

    def publish(self, container: str) -> str:
        """Make the post public. Returns its media id."""
        return self._call("POST", f"{self.account()['id']}/media_publish", creation_id=container)["id"]

    def link(self, media_id: str) -> str:
        try:
            return self._call("GET", media_id, fields="permalink").get("permalink", "")
        except InstagramError:
            return ""  # the post is up; a missing link is not worth failing over
