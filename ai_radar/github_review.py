"""Phone approval through GitHub issues: one issue per post, and you answer with a comment.

To use another channel, write a class with the same methods and pass it to `cloud.Cloud`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import requests

LABEL = "ai-radar"
HELP = ("Reply with one of these:\n\n"
        "- `approve` to post it\n"
        "- `approve now` to skip the gap between posts\n"
        "- `reject` to drop it\n"
        "- `caption: your new text` to change the caption\n"
        "- `rewrite: what to change` to have the slides written again")

_APPROVE = {"approve", "approved", "yes", "ok", "okay", "post", "post it"}
_NOW = {"approve now", "post now"}
_REJECT = {"reject", "rejected", "no", "drop", "skip"}


@dataclass
class Command:
    kind: str  # approve | now | reject | caption | rewrite | unknown
    text: str = ""
    comment_id: int = 0


def parse_command(body: str) -> Command:
    """Only an exact answer counts, so "don't approve yet" can never approve a post."""
    body = body.strip()
    m = re.match(r"(caption|rewrite)\s*:\s*(.+)", body, re.I | re.S)
    if m:
        return Command(m.group(1).lower(), m.group(2).strip())
    word = re.sub(r"[\s.!`*]+", " ", body.lower()).strip()
    for kind, words in (("now", _NOW), ("approve", _APPROVE), ("reject", _REJECT)):
        if word in words:
            return Command(kind)
    return Command("unknown")


def _plain(text: str) -> str:
    """Outside text for an issue: no accidental @mentions, links or formatting."""
    return re.sub(r"([\[\]<>`*_|])", r"\\\1", " ".join(text.split())).replace("@", "@\u200b")


@dataclass
class GitHubReview:
    repo: str  # owner/name
    token: str
    api: str = "https://api.github.com"

    @property
    def owner(self) -> str:
        return self.repo.split("/")[0]

    def _call(self, method: str, path: str, **kw):
        r = requests.request(method, f"{self.api}/repos/{self.repo}/{path}", timeout=30, headers={
            "Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json"}, **kw)
        r.raise_for_status()
        return r.json() if r.content else {}

    @staticmethod
    def _page(rec: dict, image_urls: list[str], sources: list, caption: str) -> dict:
        fence = "```"
        while fence in caption:
            fence += "`"
        body = [HELP, ""]
        if rec["flags"]:
            body += ["**Look at these first:**", *(f"- {_plain(f['message'])}" for f in rec["flags"]), ""]
        body += [f"![Slide {n}]({u})" for n, u in enumerate(image_urls, 1)]
        body += ["", "**Caption**", f"{fence}text", caption, fence, "", "**Check the facts here**",
                 *(f"- [{_plain(i.title)}]({i.url})" for i in sources)]
        return {"title": f"{rec['day']}: {rec['headline'].replace('@', '@' + chr(0x200b))}", "body": "\n".join(body)}

    def announce(self, rec: dict, image_urls: list[str], sources: list, caption: str) -> int:
        """Open the review page for a post and return its number. Assigning it to you sends the notification."""
        page = self._page(rec, image_urls, sources, caption)
        return self._call("POST", "issues", json={**page, "labels": [LABEL], "assignees": [self.owner]})["number"]

    def update(self, number: int, rec: dict, image_urls: list[str], sources: list, caption: str) -> None:
        """Show a rewritten post on its existing page, reopened in case it was closed along with the comment."""
        self._call("PATCH", f"issues/{number}", json={**self._page(rec, image_urls, sources, caption), "state": "open"})

    def reopen(self, number: int) -> None:
        self._call("PATCH", f"issues/{number}", json={"state": "open"})

    def commands(self, number: int, after: int) -> list[Command]:
        """The owner's answers newer than comment `after`, oldest first. Anyone else's are ignored."""
        found, page = [], 1
        while True:
            batch = self._call("GET", f"issues/{number}/comments", params={"per_page": 100, "page": page})
            for c in batch:
                if c["id"] > after and c["user"]["login"].lower() == self.owner.lower() and c["user"]["type"] == "User":
                    cmd = parse_command(c["body"] or "")
                    cmd.comment_id = c["id"]
                    found.append(cmd)
            if len(batch) < 100:
                return sorted(found, key=lambda c: c.comment_id)
            page += 1

    def reply(self, number: int, text: str) -> int:
        return self._call("POST", f"issues/{number}/comments", json={"body": text})["id"]

    def close(self, number: int, text: str) -> None:
        self.reply(number, text)
        self._call("PATCH", f"issues/{number}", json={"state": "closed"})
