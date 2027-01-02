"""Phone approval through GitHub issues: one issue per post, and you answer with a comment.

GitHub also emails every draft to the owner and turns a reply to that email into the owner's comment, so
answering from Gmail needs nothing extra. The reply address in each email is private to the owner's account
and that post, so an email that merely claims to be from the owner reaches nobody's page.

To use another channel, write a class with the same methods and pass it to `cloud.Cloud`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import requests

LABEL = "ai-radar"
PRACTICE = "ai-radar-practice"
HELP = ("Reply with one of these:\n\n"
        "- `approve` to post it\n"
        "- `approve now` to skip the gap between posts\n"
        "- `reject` to drop it\n"
        "- `caption: your new text` to change the caption\n"
        "- `take: your own opinion` to change the line on the \"My take\" slide\n"
        "- `rewrite: what to change` to have the slides written again")

_APPROVE = {"approve", "approved", "yes", "ok", "okay", "post", "post it"}
_NOW = {"approve now", "post now"}
_REJECT = {"reject", "rejected", "no", "drop", "skip"}


@dataclass
class Command:
    kind: str  # approve | now | reject | caption | take | rewrite | unknown
    text: str = ""
    comment_id: int = 0


# What mail apps add around a reply. GitHub removes most of it, but does not promise to.
_QUOTE_INTRO = re.compile(r"^On\b[^\n]*(?:\n(?![ \t]*$)[^\n]*?){0,3}?\bwrote:[ \t]*$", re.M)
_MAIL_LINES = re.compile(r"^(?:>.*|[ \t]*Message ID:.*|[ \t]*(?:Sent from|Get Outlook for) .*)$", re.M | re.I)
_SIGNATURE = re.compile(r"^--[ \t]*$.*", re.M | re.S)


def _own_words(body: str) -> str:
    """The reply without quoted text or a signature. Anything written below a quote is kept, so
    "approve", a quote, then "but fix slide 2 first" still does not read as an approval."""
    body = body.replace("\r\n", "\n").replace("\u200b", "")
    for junk in (_QUOTE_INTRO, _MAIL_LINES, _SIGNATURE):
        body = junk.sub("", body)
    return body.strip()


def _unwrap(text: str) -> str:
    """Mail apps break long lines at about 75 characters. Join those breaks again, and only those."""
    lines = text.split("\n")
    if max(map(len, lines)) > 80:
        return text  # nothing wrapped this
    out = lines[0]
    for before, line in zip(lines, lines[1:]):
        wrapped = before.strip() and line.strip() and len(before.rstrip()) + 1 + len(line.split()[0]) > 72
        out = f"{out.rstrip()} {line.lstrip()}" if wrapped else f"{out}\n{line}"
    return out


def parse_command(body: str) -> Command:
    """Only an exact answer counts, so "don't approve yet" can never approve a post."""
    body = _own_words(body)
    m = re.match(r"(caption|take|rewrite)\s*:\s*(.+)", body, re.I | re.S)
    if m:
        return Command(m.group(1).lower(), _unwrap(m.group(2).strip()))
    word = re.sub(r"[\s.!`*]+", " ", body.lower()).strip()
    for kind, words in (("now", _NOW), ("approve", _APPROVE), ("reject", _REJECT)):
        if word in words:
            return Command(kind)
    return Command("unknown")


def _plain(text: str) -> str:
    """Outside text for an issue: no accidental @mentions, links or formatting."""
    return re.sub(r"([\[\]<>`*_|#])", r"\\\1", " ".join(text.split())).replace("@", "@\u200b")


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

    def announce(self, rec: dict, label: str = LABEL) -> int:
        """Open the page for a post and return its number. The draft itself follows through `show`."""
        # The title never changes afterwards: Gmail groups by subject, and a second conversation holding an
        # old draft would invite an approval of the wrong version.
        title = f"{rec['day']}: {rec['headline'].replace('@', '@' + chr(0x200b))}"
        body = "The newest draft is the last one below. To answer, comment here or reply to its email.\n\n" + HELP
        return self._call("POST", "issues", json={"title": title, "body": body, "labels": [label],
                                                  "assignees": [self.owner]})["number"]

    def show(self, number: int, rec: dict, image_urls: list[str], sources: list, caption: str, note: str = "") -> int:
        """Send a draft as a comment and return its id. GitHub emails comments in full, slides included,
        but sends nothing useful when a page is opened or edited."""
        body = [f"@{self.owner} {note or 'New draft.'} Reply `approve`, `reject`, or `rewrite: what to change`.",
                "", f"### {_plain(rec['headline'])}", ""]
        if rec["flags"]:
            body += ["**Look at these first:**", *(f"- {_plain(f['message'])}" for f in rec["flags"]), ""]
        body += [f"![Slide {n}]({u})\n" for n, u in enumerate(image_urls, 1)]
        if rec["post"].take:
            whose = "Your line" if rec["post"].own_take else "I drafted this line, and it goes out as your opinion"
            body += ["**My take**", "", f"> {_plain(rec['post'].take)}", "",
                     f"{whose}. To change it, reply `take: your own words`.", ""]
        body += ["**Caption**", "", *(f"> {_plain(line)}" for line in caption.splitlines()), "",
                 "**Check the facts here**", *(f"- [{_plain(i.title)}]({i.url})" for i in sources)]
        return self.reply(number, "\n".join(body))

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

    def answer_practice(self) -> None:
        """Say how a reply to a practice email was read. These pages belong to no post, so nothing can be posted."""
        for page in self._call("GET", "issues", params={"labels": PRACTICE, "state": "open"}):
            answers = self.commands(page["number"], 0)
            if answers:
                self.close(page["number"], f"It works. I read your reply as: {answers[-1].kind}. "
                                           "This was only practice, so nothing was posted.")

    def close(self, number: int, text: str) -> None:
        self.reply(number, text)
        self._call("PATCH", f"issues/{number}", json={"state": "closed"})
