"""Keeps the database and slides on a `state` branch, because a cloud run starts from an empty machine.

The branch always holds a single commit, so the repository does not grow by a megabyte a day.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

_HELPER = "!f() { echo username=x-access-token; echo \"password=$GITHUB_TOKEN\"; }; f"


@dataclass
class StateBranch:
    remote: str  # e.g. https://github.com/owner/name
    folder: Path = Path("state")
    branch: str = "state"

    def _git(self, *args: str, ok: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess:
        run = subprocess.run(["git", "-c", f"credential.helper={_HELPER}", "-c", "user.name=AI Radar",
                              "-c", "user.email=ai-radar@users.noreply.github.com", "-C", str(self.folder), *args],
                             capture_output=True, text=True)
        if run.returncode not in ok:
            raise RuntimeError(f"git {args[0]} failed: {run.stderr.strip()[:300]}")
        return run

    def load(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self._git("init", "-q")
        self._git("remote", "add", "origin", self.remote)
        # Exit 2 means "no such branch", the first run. Any other failure must stop here: carrying on
        # with an empty database would overwrite the real one.
        if self._git("ls-remote", "--exit-code", "--heads", "origin", self.branch, ok=(0, 2)).returncode == 2:
            self._git("checkout", "-q", "--orphan", self.branch)
            return
        self._git("fetch", "-q", "--depth=1", "origin", f"{self.branch}:refs/remotes/origin/{self.branch}")
        self._git("checkout", "-q", "-b", self.branch, f"origin/{self.branch}")

    def save(self) -> None:
        known = self._git("rev-parse", "--verify", "-q", f"refs/remotes/origin/{self.branch}", ok=(0, 1)).stdout.strip()
        self._git("add", "-A")
        tree = self._git("write-tree").stdout.strip()
        if known and self._git("rev-parse", f"{known}^{{tree}}").stdout.strip() == tree:
            return  # nothing changed
        commit = self._git("commit-tree", tree, "-m", "Saved state of AI Radar").stdout.strip()
        # The lease refuses to overwrite a state saved by another run since we loaded ours.
        self._git("push", "-q", f"--force-with-lease=refs/heads/{self.branch}:{known}", "origin",
                  f"{commit}:refs/heads/{self.branch}")
        self._git("update-ref", f"refs/remotes/origin/{self.branch}", commit)
        self._git("update-ref", f"refs/heads/{self.branch}", commit)
