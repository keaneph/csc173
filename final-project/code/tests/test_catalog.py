"""Open Library client against a mocked transport. The live API could not be reached when this was built."""
import asyncio

import httpx

from app.catalog import CatalogError, OpenLibraryCatalog, query_key
from app.store import Store

DOC = {"docs": [{"key": "/works/OL1W", "title": "Dune", "author_name": ["Frank Herbert"],
                 "first_publish_year": 1965, "cover_i": 123, "number_of_pages_median": 412,
                 "subject": ["Science fiction"]}]}


def make(tmp_path, handler, email="me@example.com"):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), headers={"User-Agent": "t"})
    store = Store(tmp_path / "c.db")
    cat = OpenLibraryCatalog(store, email, client=client)
    cat.pacer.interval = 0  # no sleeping in tests
    return cat


def test_parses_results_and_builds_cover_url(tmp_path):
    cat = make(tmp_path, lambda r: httpx.Response(200, json=DOC))
    books = asyncio.run(cat.search("Dune Frank Herbert"))
    assert books[0].title == "Dune" and books[0].authors == ["Frank Herbert"]
    assert books[0].cover_url == "https://covers.openlibrary.org/b/id/123-M.jpg"


def test_second_lookup_is_served_from_cache(tmp_path):
    calls = []
    cat = make(tmp_path, lambda r: (calls.append(1), httpx.Response(200, json=DOC))[1])

    async def go():
        await cat.search("Dune Frank Herbert")
        await cat.search("herbert frank dune")  # same tokens, different order
    asyncio.run(go())
    assert len(calls) == 1


def test_retries_then_raises_catalog_error(tmp_path, monkeypatch):
    async def no_sleep(_): return None
    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    calls = []
    cat = make(tmp_path, lambda r: (calls.append(1), httpx.Response(503))[1])
    try:
        asyncio.run(cat.search("Dune Frank Herbert"))
        raise AssertionError("expected CatalogError")
    except CatalogError:
        pass
    assert len(calls) == 3


def test_empty_result_retries_with_any_of_the_distinctive_words(tmp_path):
    queries = []

    def handler(r):
        queries.append(r.url.params["q"])
        return httpx.Response(200, json={"docs": []} if len(queries) == 1 else DOC)
    cat = make(tmp_path, handler)
    books = asyncio.run(cat.search("The wrong Dune extra Frank Herbert"))
    assert len(queries) == 2 and books and " OR " in queries[1]


def test_misses_are_not_cached(tmp_path):
    calls = []
    cat = make(tmp_path, lambda r: (calls.append(1), httpx.Response(200, json={"docs": []}))[1])

    async def go():
        await cat.search("zz qq")
        await cat.search("zz qq")
    asyncio.run(go())
    assert len(calls) == 2  # short words: no OR retry, but both lookups hit the network


def test_query_key_is_order_insensitive():
    assert query_key("Dune Frank Herbert") == query_key("herbert, FRANK dune")


def test_google_books_is_pooled_when_open_library_is_weak(tmp_path):
    seen = []

    def handler(r):
        seen.append(r.url.host)
        if r.url.host == "openlibrary.org":
            return httpx.Response(200, json={"docs": [{"key": "/works/1", "title": "Making Money", "author_name": ["Terry Pratchett"]}]})
        return httpx.Response(200, json={"items": [{"id": "g1", "volumeInfo": {
            "title": "Making Certain It Goes On", "authors": ["Richard Hugo"], "publishedDate": "1984"}}]})
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cat = OpenLibraryCatalog(Store(tmp_path / "g.db"), "me@example.com", google_key="k", client=client)
    cat.pacer.interval = 0
    books = asyncio.run(cat.search("Making Certain It Goes On Richard Hugo"))
    assert "www.googleapis.com" in seen and any(b.source == "googlebooks" for b in books)
