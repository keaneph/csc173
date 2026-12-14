"""Frozen, offline catalogue: an SQLite full-text index built once from an Open Library dump.

Why: the study must see the same catalogue on every run (a fixed answer key), lookups should not wait on the
network or a rate limit, and Open Library asks bulk users to use its monthly dumps instead of the API.

Build (once, from https://openlibrary.org/developers/dumps):
    python -m tools.build_catalog --works ol_dump_works_latest.txt.gz --authors ol_dump_authors_latest.txt.gz \
        --out data/catalog.db --dump-date 2026-10-31
or from a plain CSV list of books (e.g. the Library Dataset target list):
    python -m tools.build_catalog --csv library_books.csv --key-prefix lib --out data/library.db

Use:  SHELF_CATALOG=local SHELF_CATALOG_DB=data/catalog.db
Retrieval is BM25 over title + author words, then the usual alignment score reranks the top 50 in matcher.decide.
"""

from __future__ import annotations

import csv
import gzip
import json
import sqlite3
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

from .matcher import normalize, tokens
from .models import Book

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS works (key TEXT PRIMARY KEY, title TEXT, authors TEXT, year INTEGER, editions INTEGER);
CREATE TABLE IF NOT EXISTS redirects (key TEXT PRIMARY KEY, location TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS works_fts USING fts5(key UNINDEXED, title, authors,
    tokenize = "unicode61 remove_diacritics 2");
"""


def _open(path: str | Path) -> Iterator[str]:
    p = str(path)
    opener = gzip.open if p.endswith(".gz") else open
    with opener(p, "rt", encoding="utf-8", errors="replace") as f:
        yield from f


def _dump_rows(path: str | Path, wanted: str) -> Iterator[tuple[str, dict]]:
    """Rows of an Open Library TSV dump: type, key, revision, last_modified, JSON."""
    for line in _open(path):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 5 or parts[0] != wanted:
            continue
        try:
            yield parts[1], json.loads(parts[4])
        except json.JSONDecodeError:
            continue


def _year(text) -> int | None:
    if not text:
        return None
    digits = "".join(c if c.isdigit() else " " for c in str(text)).split()
    years = [int(d) for d in digits if len(d) == 4 and 1000 <= int(d) <= 2100]
    return years[0] if years else None


class CatalogBuilder:
    """Streams records into the index in batches, so a multi-gigabyte dump never sits in memory."""

    def __init__(self, out: str | Path):
        self.path = Path(out)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()
        self.db = sqlite3.connect(self.path)
        self.db.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;" + SCHEMA)
        self.n = 0

    def add_many(self, rows: Iterable[tuple[str, str, list[str], int | None, int]]) -> None:
        batch = []
        for row in rows:
            batch.append(row)
            if len(batch) >= 20000:
                self._flush(batch)
                batch = []
        self._flush(batch)

    def _flush(self, batch) -> None:
        if not batch:
            return
        self.db.executemany("INSERT OR REPLACE INTO works VALUES (?,?,?,?,?)",
                            [(k, t, json.dumps(a), y, e) for k, t, a, y, e in batch])
        self.db.executemany("INSERT INTO works_fts VALUES (?,?,?)", [(k, t, " ".join(a)) for k, t, a, _, _ in batch])
        self.db.commit()
        self.n += len(batch)

    def add_redirects(self, pairs: Iterable[tuple[str, str]]) -> None:
        self.db.executemany("INSERT OR REPLACE INTO redirects VALUES (?,?)", pairs)
        self.db.commit()

    def finish(self, **meta) -> int:
        meta = {**meta, "works": str(self.n), "built": time.strftime("%Y-%m-%dT%H:%M:%S")}
        self.db.executemany("INSERT OR REPLACE INTO meta VALUES (?,?)", [(k, str(v)) for k, v in meta.items()])
        self.db.execute("INSERT INTO works_fts(works_fts) VALUES ('optimize')")
        self.db.commit()
        self.db.close()
        return self.n


def build_from_ol_dump(out: str | Path, works_dump: str | Path, authors_dump: str | Path,
                       dump_date: str = "unknown", log=print) -> int:
    """Two passes: author names into a temporary table, then works joined to them in batches."""
    b = CatalogBuilder(out)
    b.db.execute("CREATE TEMP TABLE authors (key TEXT PRIMARY KEY, name TEXT)")
    batch = []
    for key, rec in _dump_rows(authors_dump, "/type/author"):
        if rec.get("name"):
            batch.append((key, rec["name"]))
        if len(batch) >= 50000:
            b.db.executemany("INSERT OR REPLACE INTO temp.authors VALUES (?,?)", batch)
            batch = []
    b.db.executemany("INSERT OR REPLACE INTO temp.authors VALUES (?,?)", batch)
    log("authors loaded")

    def works() -> Iterator[tuple[str, str, list[str], int | None, int]]:
        pending: list[tuple[str, dict]] = []

        def drain():
            keys = {a for _, r in pending for a in _author_keys(r)}
            names: dict[str, str] = {}
            ks = list(keys)
            for i in range(0, len(ks), 900):  # SQLite caps bound parameters
                chunk = ks[i:i + 900]
                q = f"SELECT key, name FROM temp.authors WHERE key IN ({','.join('?' * len(chunk))})"
                names.update(b.db.execute(q, chunk).fetchall())
            for key, r in pending:
                title = r.get("title") or ""
                if r.get("subtitle"):
                    title = f"{title}: {r['subtitle']}"
                if title:
                    yield (key, title, [names[a] for a in _author_keys(r) if a in names],
                           _year(r.get("first_publish_date")), 0)

        for key, rec in _dump_rows(works_dump, "/type/work"):
            pending.append((key, rec))
            if len(pending) >= 20000:
                yield from drain()
                pending = []
        yield from drain()

    b.add_many(works())
    b.add_redirects((k, r.get("location", "")) for k, r in _dump_rows(works_dump, "/type/redirect"))
    log(f"works indexed: {b.n}")
    return b.finish(source="openlibrary-dump", dump_date=dump_date)


def _author_keys(rec: dict) -> list[str]:
    out = []
    for a in rec.get("authors") or []:
        k = (a.get("author") or {}).get("key") if isinstance(a, dict) else None
        if k:
            out.append(k)
    return out


def build_from_csv(out: str | Path, csv_path: str | Path, key_prefix: str = "csv", title_col: str = "title",
                   author_col: str = "author", holdout_frac: float = 0.0, seed: int = 0) -> int:
    """One row per book; the key is <prefix>:<row number>, which the Library Dataset loader uses too.

    holdout_frac > 0 leaves a seeded random share of books OUT of the index (listed in meta). Those books are then
    genuinely missing from the catalogue, which is how the open-set case is tested on a closed-set dataset."""
    import random

    b = CatalogBuilder(out)
    rng = random.Random(seed)
    held: list[str] = []

    def rows():
        with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
            for i, r in enumerate(csv.DictReader(f)):
                title = (r.get(title_col) or "").strip()
                if title:
                    key = f"{key_prefix}:{i}"
                    if holdout_frac and rng.random() < holdout_frac:
                        held.append(key)
                        continue
                    authors = [a.strip() for a in (r.get(author_col) or "").split(";") if a.strip()]
                    yield key, title, authors, None, 0

    b.add_many(rows())
    return b.finish(source=f"csv:{Path(csv_path).name}", holdout_frac=holdout_frac, holdout_seed=seed,
                    holdout_keys=json.dumps(held))


class LocalCatalog:
    """Same interface as OpenLibraryCatalog, backed by the frozen index. Read-only, thread-safe per call."""

    def __init__(self, path: str | Path, limit: int = 50):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"catalogue index not found: {self.path} (build it with tools.build_catalog)")
        self.limit = limit
        self.meta = dict(self._db().execute("SELECT k, v FROM meta").fetchall())

    def _db(self) -> sqlite3.Connection:
        return sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)

    def _query(self, db, match: str) -> list[Book]:
        rows = db.execute("SELECT w.key, w.title, w.authors, w.year FROM works_fts f JOIN works w ON w.key = f.key "
                          "WHERE works_fts MATCH ? ORDER BY bm25(works_fts, 0, 2.0, 1.0) LIMIT ?",
                          (match, self.limit)).fetchall()
        return [Book(key=k, title=t, authors=json.loads(a), year=y, source="local") for k, t, a, y in rows]

    def lookup(self, text: str) -> tuple[list[Book], dict]:
        t0 = time.perf_counter()
        words = [w for w in dict.fromkeys(tokens(text)) if w.isalnum()][:12]
        calls = []
        books: list[Book] = []
        if words:
            db = self._db()
            try:
                exact = " OR ".join(f'"{w}"' for w in words)
                books = self._query(db, exact)
                calls.append({"source": "local", "query": exact, "n": len(books)})
                if not books:  # OCR damaged every word: try 4-letter prefixes
                    pref = " OR ".join(f'"{w[:4]}"*' for w in words if len(w) >= 4)
                    if pref:
                        books = self._query(db, pref)
                        calls.append({"source": "local-prefix", "query": pref, "n": len(books)})
            finally:
                db.close()
        ms = round((time.perf_counter() - t0) * 1000)
        for c in calls:
            c["ms"] = ms
        return books, {"cache_hit": False, "calls": calls}

    async def search(self, text: str) -> list[Book]:
        return self.lookup(text)[0]

    async def search_traced(self, text: str) -> tuple[list[Book], dict]:
        return self.lookup(text)

    def resolve(self, key: str) -> str:
        """Follow merge redirects so a label made against an older dump still names the current work."""
        db = self._db()
        try:
            for _ in range(5):
                row = db.execute("SELECT location FROM redirects WHERE key = ?", (key,)).fetchone()
                if not row or not row[0]:
                    return key
                key = row[0]
            return key
        finally:
            db.close()

    def has(self, key: str) -> bool:
        db = self._db()
        try:
            return db.execute("SELECT 1 FROM works WHERE key = ?", (self.resolve(key),)).fetchone() is not None
        finally:
            db.close()

    def find_title(self, title: str, author: str = "") -> str | None:
        """Best key for an exact normalised title (and first author, if given): used to pre-fill labels."""
        books, _ = self.lookup(f"{title} {author}")
        want = normalize(title)
        for b in books:
            if normalize(b.title.split(":")[0]) == want or normalize(b.title) == want:
                if not author or (b.authors and normalize(author).split()[-1:] == normalize(b.authors[0]).split()[-1:]):
                    return b.key
        return None

    async def aclose(self) -> None:
        return None
