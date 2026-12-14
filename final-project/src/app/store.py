"""SQLite persistence: photos, spines, the catalogue cache, and the user's corrections."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
    id TEXT PRIMARY KEY,
    sha256 TEXT UNIQUE NOT NULL,
    created REAL NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    segmenter TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'processing',
    meta TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS spines (
    photo_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY (photo_id, idx)
);
CREATE TABLE IF NOT EXISTS catalog_cache (
    query TEXT PRIMARY KEY,
    created REAL NOT NULL,
    books TEXT NOT NULL
);
"""


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(SCHEMA)
            try:  # databases made by an earlier version lack the column
                self._db.execute("ALTER TABLE photos ADD COLUMN meta TEXT NOT NULL DEFAULT '{}'")
            except sqlite3.OperationalError:
                pass

    def _exec(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock, self._db:
            return self._db.execute(sql, args).fetchall()

    # photos
    def find_photo_by_hash(self, sha: str) -> dict[str, Any] | None:
        rows = self._exec("SELECT * FROM photos WHERE sha256=?", (sha,))
        return dict(rows[0]) if rows else None

    def add_photo(self, pid: str, sha: str, width: int, height: int, segmenter: str) -> None:
        self._exec("INSERT INTO photos(id, sha256, created, width, height, segmenter) VALUES (?,?,?,?,?,?)",
                   (pid, sha, time.time(), width, height, segmenter))

    def get_photo(self, pid: str) -> dict[str, Any] | None:
        rows = self._exec("SELECT * FROM photos WHERE id=?", (pid,))
        return dict(rows[0]) if rows else None

    def set_photo_status(self, pid: str, status: str) -> None:
        self._exec("UPDATE photos SET status=? WHERE id=?", (status, pid))

    def set_photo_meta(self, pid: str, meta: dict[str, Any]) -> None:
        self._exec("UPDATE photos SET meta=? WHERE id=?", (json.dumps(meta), pid))

    def delete_photo(self, pid: str) -> None:
        self._exec("DELETE FROM spines WHERE photo_id=?", (pid,))
        self._exec("DELETE FROM photos WHERE id=?", (pid,))

    # spines
    def save_spine(self, pid: str, idx: int, data: dict[str, Any]) -> None:
        self._exec("INSERT OR REPLACE INTO spines(photo_id, idx, data) VALUES (?,?,?)",
                   (pid, idx, json.dumps(data)))

    def load_spines(self, pid: str) -> list[dict[str, Any]]:
        rows = self._exec("SELECT data FROM spines WHERE photo_id=? ORDER BY idx", (pid,))
        return [json.loads(r["data"]) for r in rows]

    # catalogue cache
    def cache_get(self, query: str, ttl_days: int) -> list[dict[str, Any]] | None:
        rows = self._exec("SELECT created, books FROM catalog_cache WHERE query=?", (query,))
        if not rows or time.time() - rows[0]["created"] > ttl_days * 86400:
            return None
        return json.loads(rows[0]["books"])

    def cache_put(self, query: str, books: list[dict[str, Any]]) -> None:
        self._exec("INSERT OR REPLACE INTO catalog_cache(query, created, books) VALUES (?,?,?)",
                   (query, time.time(), json.dumps(books)))
