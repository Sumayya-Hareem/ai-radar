"""SQLite persistence: items, triage results and generated posts."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .models import Item, Post, Triage
from .util import days_ago_iso, to_iso, utcnow

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id TEXT PRIMARY KEY, source TEXT, title TEXT, url TEXT, published TEXT,
    summary TEXT, points INTEGER DEFAULT 0, fetched_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_items_published ON items(published);
CREATE TABLE IF NOT EXISTS triage (
    item_id TEXT PRIMARY KEY, data TEXT NOT NULL, created_at TEXT
);
CREATE TABLE IF NOT EXISTS posts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, kind TEXT, status TEXT,
    lead_item_id TEXT, headline TEXT, post TEXT, flags TEXT, out_dir TEXT
);
"""

STATUSES = ("draft", "flagged", "approved", "rejected", "expired",
            "queued", "publishing", "published", "failed")  # the last four are used only by the cloud run
# Added after the first version, so an older database gets them when it is opened.
ADDED = {"slot": "TEXT DEFAULT ''", "day": "TEXT DEFAULT ''", "issue": "INTEGER DEFAULT 0",
         "seen_comment": "INTEGER DEFAULT 0", "urgent": "INTEGER DEFAULT 0", "container": "TEXT DEFAULT ''",
         "media_id": "TEXT DEFAULT ''", "published_at": "TEXT DEFAULT ''",
         "rewrite_note": "TEXT DEFAULT ''", "rewrite_tries": "INTEGER DEFAULT 0", "shown_comment": "INTEGER DEFAULT 0"}


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        have = {r["name"] for r in self.conn.execute("PRAGMA table_info(posts)")}
        with self.conn:
            for col, kind in ADDED.items():
                if col not in have:
                    self.conn.execute(f"ALTER TABLE posts ADD COLUMN {col} {kind}")

    # ---- items -------------------------------------------------------------
    def upsert_items(self, items: list[Item]) -> int:
        """Insert unseen items (dedupe by canonical-URL id). Returns how many were new."""
        new, now = 0, to_iso(utcnow())
        with self.conn:
            for it in items:
                cur = self.conn.execute(
                    "INSERT OR IGNORE INTO items VALUES (?,?,?,?,?,?,?,?)",
                    (it.id, it.source, it.title, it.url, it.published, it.summary, it.points, now),
                )
                new += cur.rowcount
        return new

    @staticmethod
    def _item(row: sqlite3.Row) -> Item:
        return Item(**{k: row[k] for k in ("id", "source", "title", "url", "published", "summary", "points")})

    def get_items(self, ids: list[str]) -> dict[str, Item]:
        if not ids:
            return {}
        q = ",".join("?" * len(ids))
        rows = self.conn.execute(f"SELECT * FROM items WHERE id IN ({q})", ids).fetchall()
        return {r["id"]: self._item(r) for r in rows}

    def update_summary(self, item: Item) -> None:
        with self.conn:
            self.conn.execute("UPDATE items SET summary = ? WHERE id = ?", (item.summary, item.id))

    def untriaged(self, days: float, limit: int) -> list[Item]:
        rows = self.conn.execute(
            "SELECT i.* FROM items i LEFT JOIN triage t ON t.item_id = i.id "
            "WHERE t.item_id IS NULL AND i.published >= ? ORDER BY i.published DESC LIMIT ?",
            (days_ago_iso(days), limit),
        ).fetchall()
        return [self._item(r) for r in rows]

    # ---- triage ------------------------------------------------------------
    def save_triage(self, t: Triage) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO triage VALUES (?,?,?)",
                (t.item_id, t.model_dump_json(), to_iso(utcnow())),
            )

    def triaged_pairs(self, days: float) -> list[tuple[Item, Triage]]:
        rows = self.conn.execute(
            "SELECT i.*, t.data AS tdata FROM items i JOIN triage t ON t.item_id = i.id "
            "WHERE i.published >= ?",
            (days_ago_iso(days),),
        ).fetchall()
        return [(self._item(r), Triage.model_validate_json(r["tdata"])) for r in rows]

    # ---- posts -------------------------------------------------------------
    def save_post(self, post: Post, flags: list[dict], out_dir: str, lead_item_id: str,
                  slot: str = "", day: str = "") -> int:
        status = "flagged" if flags else "draft"
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO posts (created_at, kind, status, lead_item_id, headline, post, flags, out_dir, "
                "slot, day) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (to_iso(utcnow()), post.kind, status, lead_item_id, post.headline,
                 post.model_dump_json(), json.dumps(flags), str(out_dir), slot, day),
            )
        return int(cur.lastrowid)

    def used_lead_ids(self) -> set[str]:
        """Stories already turned into a post (any status) so we never repeat a lead."""
        return {r[0] for r in self.conn.execute("SELECT lead_item_id FROM posts")}

    def recent_leads(self, days: float) -> list[tuple[Item, Triage]]:
        """Lead stories of recent posts, used to spot the same news arriving from another site."""
        rows = self.conn.execute(
            "SELECT i.*, t.data AS tdata FROM posts p JOIN items i ON i.id = p.lead_item_id "
            "JOIN triage t ON t.item_id = i.id WHERE p.created_at >= ?", (days_ago_iso(days),)).fetchall()
        return [(self._item(r), Triage.model_validate_json(r["tdata"])) for r in rows]

    def day_slots(self, day: str) -> set[str]:
        """Slots already filled on a day. A rejected post frees its slot, so a rerun replaces it."""
        rows = self.conn.execute("SELECT slot FROM posts WHERE day = ? AND slot != '' AND status != 'rejected'", (day,))
        return {r[0] for r in rows}

    def day_kinds(self, day: str) -> set[str]:
        rows = self.conn.execute("SELECT kind FROM posts WHERE day = ? AND slot LIKE 'rotating%' "
                                 "AND status != 'rejected'", (day,))
        return {r[0] for r in rows}

    def last_used_kinds(self) -> dict[str, int]:
        """Newest post id per kind among rotating posts: the lowest is the topic that has waited longest."""
        rows = self.conn.execute("SELECT kind, MAX(id) FROM posts WHERE slot LIKE 'rotating%' GROUP BY kind")
        return {r[0]: r[1] for r in rows}

    def recent_themes(self, limit: int = 50) -> list[str]:
        """Background colors of earlier posts, newest first."""
        rows = self.conn.execute("SELECT post FROM posts ORDER BY id DESC LIMIT ?", (limit,))
        return [t for t in (json.loads(r[0]).get("theme") for r in rows) if t]

    def expire_stale(self, days: float) -> int:
        """Drop daily posts nobody approved in time. Approved and rejected posts are untouched."""
        with self.conn:
            cur = self.conn.execute(
                "UPDATE posts SET status = 'expired' WHERE slot != '' AND status IN ('draft','flagged') "
                "AND created_at < ?", (days_ago_iso(days),))
        return cur.rowcount

    def last_post_kind(self) -> str | None:
        row = self.conn.execute("SELECT kind FROM posts ORDER BY id DESC LIMIT 1").fetchone()
        return row[0] if row else None

    @staticmethod
    def _post_row(r: sqlite3.Row) -> dict:
        return {
            "id": r["id"], "created_at": r["created_at"], "kind": r["kind"], "status": r["status"],
            "lead_item_id": r["lead_item_id"], "headline": r["headline"],
            "post": Post.model_validate_json(r["post"]), "flags": json.loads(r["flags"] or "[]"),
            "out_dir": r["out_dir"], **{c: r[c] if r[c] is not None else (0 if "INTEGER" in k else "") for c, k in ADDED.items()},
        }

    def list_posts(self, status: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM posts", ()
        if status:
            sql, args = sql + " WHERE status = ?", (status,)
        rows = self.conn.execute(sql + " ORDER BY id DESC", args).fetchall()
        return [self._post_row(r) for r in rows]

    def get_post(self, post_id: int) -> dict | None:
        r = self.conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
        return self._post_row(r) if r else None

    def set_status(self, post_id: int, status: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        with self.conn:
            self.conn.execute("UPDATE posts SET status = ? WHERE id = ?", (status, post_id))

    def set_fields(self, post_id: int, **fields) -> None:
        if not fields.keys() <= ADDED.keys():
            raise ValueError(f"unknown fields: {sorted(fields.keys() - ADDED.keys())}")
        sets = ", ".join(f"{c} = ?" for c in fields)
        with self.conn:
            self.conn.execute(f"UPDATE posts SET {sets} WHERE id = ?", (*fields.values(), post_id))

    def replace_post(self, post_id: int, post: Post, flags: list[dict], out_dir: str) -> None:
        """Swap in a rewritten version. It needs a new approval, so it goes back to draft."""
        with self.conn:
            self.conn.execute("UPDATE posts SET post = ?, headline = ?, flags = ?, out_dir = ?, status = ? WHERE id = ?",
                              (post.model_dump_json(), post.headline, json.dumps(flags), out_dir,
                               "flagged" if flags else "draft", post_id))

    def update_post(self, post_id: int, post: Post) -> None:
        with self.conn:
            self.conn.execute("UPDATE posts SET post = ?, headline = ? WHERE id = ?",
                              (post.model_dump_json(), post.headline, post_id))
