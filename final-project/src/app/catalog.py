"""Book catalogues. Open Library is the primary source; 'fake' is an offline demo catalogue.

Open Library asks anonymous clients to stay at 1 request/second and allows 3/second when the
User-Agent names the app and a contact email, so the client paces itself and every answer is
cached in SQLite. Google Books is a secondary source used only if SHELF_GOOGLE_BOOKS_KEY is set.
"""

from __future__ import annotations

import asyncio
import time
from typing import Protocol

import httpx

from . import __version__
from .matcher import normalize, score, tokens
from .models import Book
from .store import Store

OL_SEARCH = "https://openlibrary.org/search.json"
OL_FIELDS = "key,title,author_name,first_publish_year,cover_i,number_of_pages_median,subject"
GB_VOLUMES = "https://www.googleapis.com/books/v1/volumes"


class CatalogError(RuntimeError):
    pass


class Catalog(Protocol):
    async def search(self, text: str) -> list[Book]: ...

    async def search_traced(self, text: str) -> tuple[list[Book], dict]: ...


def query_key(text: str) -> str:
    """Cache key: the meaningful tokens, sorted, so 'Dune Frank Herbert' and 'herbert frank dune' share."""
    return " ".join(sorted(set(tokens(text))))


class _Pacer:
    """Allows one request per `interval` seconds across all concurrent tasks."""

    def __init__(self, interval: float):
        self.interval = interval
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            delay = self._next - now
            self._next = max(now, self._next) + self.interval
        if delay > 0:
            await asyncio.sleep(delay)


class OpenLibraryCatalog:
    def __init__(self, store: Store, contact_email: str | None = None, google_key: str | None = None,
                 ttl_days: int = 30, client: httpx.AsyncClient | None = None):
        agent = f"ShelfScanner/{__version__}" + (f" ({contact_email})" if contact_email else "")
        self.client = client or httpx.AsyncClient(headers={"User-Agent": agent}, timeout=15.0)
        self.store = store
        self.google_key = google_key
        self.ttl_days = ttl_days
        self.pacer = _Pacer(1 / 3 if contact_email else 1.0)

    async def search(self, text: str) -> list[Book]:
        return (await self.search_traced(text))[0]

    async def search_traced(self, text: str) -> tuple[list[Book], dict]:
        """Books plus a trace for the dev panel: cache hit or not, and every request made."""
        trace: dict = {"cache_hit": False, "calls": []}
        key = query_key(text)
        if not key:
            return [], trace
        cached = self.store.cache_get(key, self.ttl_days)
        if cached is not None:
            trace["cache_hit"] = True
            return [Book.from_dict(b) for b in cached], trace
        books = await self._open_library(text, trace=trace)
        if not books or max(score(text, b) for b in books) < 90:
            # Noisy OCR ("WORRTH The (CO) Sisters rnte COLETED") makes an all-words query find nothing
            # or the wrong thing. Also ask for ANY of the longest words and pool the answers: the
            # matcher then ranks them, so the right book only has to appear in one of the lists.
            words = sorted({t for t in tokens(text) if len(t) >= 4}, key=len, reverse=True)[:6]
            if words:
                seen = {(x.source, x.key) for x in books}
                extra = await self._open_library(" OR ".join(words), raw=True, trace=trace)
                books += [x for x in extra if (x.source, x.key) not in seen]
        if self.google_key and (len(books) < 3 or max(score(text, b) for b in books) < 70):
            try:
                books += await self._google(text, trace=trace)
            except CatalogError:
                pass  # the second source is best-effort
        if books:  # never cache a miss: a better query strategy later should get a fresh try
            self.store.cache_put(key, [b.to_dict() for b in books])
        return books, trace

    async def _get(self, url: str, params: dict) -> dict:
        last: Exception | None = None
        for attempt in range(3):
            await self.pacer.wait()
            try:
                r = await self.client.get(url, params=params)
                if r.status_code in (429, 500, 502, 503, 504):
                    await asyncio.sleep(1.5 * (attempt + 1))
                    last = CatalogError(f"HTTP {r.status_code}")
                    continue
                r.raise_for_status()
                return r.json()
            except httpx.HTTPError as e:
                last = e
                await asyncio.sleep(1.0 * (attempt + 1))
        raise CatalogError(f"catalogue unreachable: {last}")

    async def _open_library(self, text: str, raw: bool = False, trace: dict | None = None) -> list[Book]:
        q = text if raw else normalize(text)
        t0 = time.perf_counter()
        data = await self._get(OL_SEARCH, {"q": q, "fields": OL_FIELDS, "limit": 10})
        out = []
        for d in data.get("docs", []):
            cover = d.get("cover_i")
            out.append(Book(
                key=d.get("key", ""),
                title=d.get("title", ""),
                authors=d.get("author_name", [])[:3],
                year=d.get("first_publish_year"),
                cover_url=f"https://covers.openlibrary.org/b/id/{cover}-M.jpg" if cover else None,
                pages=d.get("number_of_pages_median"),
                subjects=d.get("subject", [])[:6],
                source="openlibrary",
            ))
        if trace is not None:
            trace["calls"].append({"source": "openlibrary", "query": q, "ms": round((time.perf_counter() - t0) * 1000),
                                   "n": len(out)})
        return out

    async def _google(self, text: str, trace: dict | None = None) -> list[Book]:
        t0 = time.perf_counter()
        data = await self._get(GB_VOLUMES, {"q": normalize(text), "maxResults": 8, "key": self.google_key})
        out = []
        for item in data.get("items", []):
            v = item.get("volumeInfo", {})
            year = (v.get("publishedDate") or "")[:4]
            thumb = (v.get("imageLinks") or {}).get("thumbnail")
            out.append(Book(
                key=item.get("id", ""),
                title=v.get("title", ""),
                authors=v.get("authors", [])[:3],
                year=int(year) if year.isdigit() else None,
                cover_url=thumb.replace("http://", "https://") if thumb else None,
                pages=v.get("pageCount"),
                subjects=v.get("categories", [])[:6],
                source="googlebooks",
            ))
        if trace is not None:
            trace["calls"].append({"source": "googlebooks", "query": normalize(text), "ms": round((time.perf_counter() - t0) * 1000),
                                   "n": len(out)})
        return out

    async def aclose(self) -> None:
        await self.client.aclose()


# --- offline demo catalogue -------------------------------------------------------------------

_DEMO = [
    ("The Hobbit", "J.R.R. Tolkien", 1937, 310, "Fantasy"),
    ("Dune", "Frank Herbert", 1965, 412, "Science fiction"),
    ("1984", "George Orwell", 1949, 328, "Dystopia"),
    ("Pride and Prejudice", "Jane Austen", 1813, 279, "Romance"),
    ("To Kill a Mockingbird", "Harper Lee", 1960, 281, "Classics"),
    ("The Great Gatsby", "F. Scott Fitzgerald", 1925, 180, "Classics"),
    ("Brave New World", "Aldous Huxley", 1932, 311, "Dystopia"),
    ("Fahrenheit 451", "Ray Bradbury", 1953, 249, "Science fiction"),
    ("The Catcher in the Rye", "J.D. Salinger", 1951, 277, "Classics"),
    ("Neuromancer", "William Gibson", 1984, 271, "Cyberpunk"),
    ("Sapiens", "Yuval Noah Harari", 2011, 443, "History"),
    ("The Pragmatic Programmer", "Andrew Hunt, David Thomas", 1999, 352, "Programming"),
    ("Clean Code", "Robert C. Martin", 2008, 464, "Programming"),
    ("Introduction to Algorithms", "Thomas H. Cormen", 1990, 1312, "Computer science"),
    ("The Name of the Wind", "Patrick Rothfuss", 2007, 662, "Fantasy"),
    ("Project Hail Mary", "Andy Weir", 2021, 476, "Science fiction"),
    ("Atomic Habits", "James Clear", 2018, 320, "Self-help"),
    ("Thinking, Fast and Slow", "Daniel Kahneman", 2011, 499, "Psychology"),
    ("The Alchemist", "Paulo Coelho", 1988, 208, "Fiction"),
    ("Educated", "Tara Westover", 2018, 334, "Memoir"),
]


class FakeCatalog:
    """Offline demo catalogue of 20 well-known books. Lets the whole app run without internet."""

    def __init__(self) -> None:
        self.books = [Book(key=f"demo{i}", title=t, authors=[a.strip() for a in au.split(",")], year=y, pages=p,
                           subjects=[s], source="demo") for i, (t, au, y, p, s) in enumerate(_DEMO)]

    async def search(self, text: str) -> list[Book]:
        return (await self.search_traced(text))[0]

    async def search_traced(self, text: str) -> tuple[list[Book], dict]:
        ranked = sorted(self.books, key=lambda b: -score(text, b))[:8]
        return ranked, {"cache_hit": False, "calls": [{"source": "demo", "query": normalize(text), "ms": 0, "n": len(ranked)}]}

    async def aclose(self) -> None:
        return None
