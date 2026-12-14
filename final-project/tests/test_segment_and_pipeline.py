import asyncio

import pytest

from app.catalog import FakeCatalog
from app.config import Settings
from app.demo import make_demo_shelf
from app.geometry import group_rows
from app.models import Book
from app.pipeline import Job, Pipeline, apply_correction
from app.segment.classical import ClassicalSegmenter
from app.store import Store


def test_classical_segmenter_finds_every_synthetic_spine():
    for seed in (1, 2, 3):
        img, titles = make_demo_shelf(seed=seed)
        assert len(ClassicalSegmenter().segment(img)) == len(titles)


def test_two_rows_detected():
    img, _ = make_demo_shelf()
    layout = group_rows(ClassicalSegmenter().segment(img))
    assert {r for r, _ in layout} == {0, 1}


class StubReader:
    """Returns the true title for spine i so the pipeline can be tested without OCR."""

    def __init__(self, texts):
        self.texts, self.i = texts, 0

    def read(self, crop):
        from app.ocr import OcrResult
        t = self.texts[self.i]
        self.i += 1
        return OcrResult(t, 0.95, "ccw")


def run_pipeline(tmp_path, texts):
    cfg = Settings(data_dir=tmp_path)
    store = Store(tmp_path / "t.db")
    store.add_photo("p1", "sha", 920, 1012, "classical")
    img, _ = make_demo_shelf()
    pipe = Pipeline(cfg, store, ClassicalSegmenter(), StubReader(texts), FakeCatalog())
    job = Job("p1")

    async def go():
        await pipe.run(job, img)
        return [e async for e in job.stream()]

    return store, asyncio.run(go())


def test_pipeline_streams_outlines_then_spines_then_done(tmp_path):
    texts = ["Dune Frank Herbert"] * 15 + [""]
    store, events = run_pipeline(tmp_path, texts)
    kinds = [e["type"] for e in events]
    assert kinds[0] == "outlines" and kinds[-1] == "done"
    spine_events = [e["spine"] for e in events if e["type"] == "spine"]
    # each read spine is announced once as "read" (catalogue next) and once final; the unreadable one only final
    assert sum(sp["status"] != "read" for sp in spine_events) == 16
    assert sum(sp["status"] == "read" for sp in spine_events) == 15
    assert kinds.count("reading") >= 1
    final = {s["idx"]: s for s in store.load_spines("p1")}
    assert sum(s["status"] == "confirmed" for s in final.values()) == 15
    assert sum(s["status"] == "unread" for s in final.values()) == 1
    assert store.get_photo("p1")["status"] == "done"


def test_correction_is_saved(tmp_path):
    store, _ = run_pipeline(tmp_path, ["zzzz qqqq"] * 16)
    book = Book(key="x", title="Real Title", authors=["A"])
    out = apply_correction(store, "p1", 3, book)
    assert out["status"] == "corrected" and out["book"]["title"] == "Real Title"
    saved = next(s for s in store.load_spines("p1") if s["idx"] == 3)
    assert saved["status"] == "corrected"
    with pytest.raises(KeyError):
        apply_correction(store, "p1", 999, book)


class BatchReader:
    """Records how many crops each call received: the pipeline must hand it whole batches."""
    name, batch_size = "batch", 4

    def __init__(self):
        self.calls = []

    def read_batch(self, crops):
        from app.ocr import OcrResult
        self.calls.append(len(crops))
        return [OcrResult("Dune Frank Herbert", 0.9, "ccw", "raw", 12) for _ in crops]


def test_batch_reader_gets_batches_and_amortised_timings(tmp_path):
    cfg = Settings(data_dir=tmp_path)
    store = Store(tmp_path / "b.db")
    store.add_photo("p1", "sha", 920, 1012, "classical")
    img, _ = make_demo_shelf()
    reader = BatchReader()
    pipe = Pipeline(cfg, store, ClassicalSegmenter(), reader, FakeCatalog())
    job = Job("p1")

    async def go():
        await pipe.run(job, img)
        return [e async for e in job.stream()]

    events = asyncio.run(go())
    assert reader.calls == [4, 4, 4, 4]
    spine_events = [e["spine"] for e in events if e["type"] == "spine"]
    m = spine_events[0]["metrics"]
    assert m["batch_size"] == 4 and m["tokens"] == 12 and "lookup_ms" in m and m["calls"][0]["source"] == "demo"
    assert events[-1]["run"]["total_ms"] >= events[-1]["run"]["segment_ms"]



class LiveReader:
    """Reports spines out of order through on_result while the batch is still 'running', like the Qwen reader."""
    name, batch_size = "live", 24

    def read_batch(self, crops, on_result=None, on_pass=None):
        from app.ocr import OcrResult
        import time as _t
        res = [OcrResult("Dune Frank Herbert", 0.9, "cw", "", 5) for _ in crops]
        if on_pass:
            on_pass(list(range(len(crops))), "cw")
        for i in sorted(range(len(crops)), key=lambda i: (i * 5) % 7):  # scattered finish order
            _t.sleep(0.005)
            if on_result:
                on_result(i, res[i])
        return res


def test_pipeline_streams_each_book_as_it_is_read(tmp_path):
    cfg = Settings(data_dir=tmp_path)
    store = Store(tmp_path / "t.db")
    store.add_photo("p1", "sha", 920, 1012, "classical")
    img, _ = make_demo_shelf()
    pipe = Pipeline(cfg, store, ClassicalSegmenter(), LiveReader(), FakeCatalog())
    job = Job("p1")

    async def go():
        await pipe.run(job, img)
        return [e async for e in job.stream()]

    events = asyncio.run(go())
    kinds = [e["type"] for e in events]
    assert kinds.index("reading") < kinds.index("spine")
    reads = [e["spine"] for e in events if e["type"] == "spine" and e["spine"]["status"] == "read"]
    assert [s["idx"] for s in reads] != sorted(s["idx"] for s in reads)  # announced in finish order, not shelf order
    done = [s["metrics"]["t_read_done_ms"] for s in reads]
    assert len(set(done)) > 1  # each book has its own finish time
    final = {s["idx"]: s for s in store.load_spines("p1")}
    assert all(s["status"] == "confirmed" for s in final.values()) and len(final) == 16
    assert events[-1]["run"]["read_ms"] >= 0


def test_scan_records_library_versions(tmp_path):
    from app.pipeline import library_versions
    v = library_versions()
    assert v["python"] and "numpy" in v
