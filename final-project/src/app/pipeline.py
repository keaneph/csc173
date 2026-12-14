"""The scan pipeline: segment, order, read, look up, decide, streaming events as it goes."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .catalog import Catalog, CatalogError
from .config import Settings
from .geometry import group_rows, warp_spine
from .matcher import decide
from .models import Book, Spine
from .ocr import SpineReader
from .segment import Segmenter
from .store import Store

log = logging.getLogger("shelf")


def library_versions() -> dict[str, str]:
    """Installed versions of the libraries that decide the results, recorded with every scan: Colab installs the
    latest transformers and sam3, and an update can change what the models output."""
    from importlib.metadata import PackageNotFoundError, version
    import sys
    out = {"python": sys.version.split()[0]}
    for pkg in ("torch", "transformers", "sam3", "rapidocr", "opencv-python-headless", "numpy"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return out


@dataclass
class Job:
    """Event log for one photo. Clients replay it from any index, so a page reload loses nothing."""

    photo_id: str
    events: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False
    t0: float = 0.0  # perf_counter at scan start: lets every spine record when it started/finished
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)

    async def emit(self, event: dict[str, Any]) -> None:
        async with self.cond:
            self.events.append(event)
            self.cond.notify_all()

    async def finish(self) -> None:
        async with self.cond:
            self.done = True
            self.cond.notify_all()

    async def stream(self, start: int = 0):
        i = start
        while True:
            async with self.cond:
                await self.cond.wait_for(lambda: i < len(self.events) or self.done)
                batch = self.events[i:]
                finished = self.done
            for ev in batch:
                yield ev
            i += len(batch)
            if finished and i >= len(self.events):
                return


class Pipeline:
    def __init__(self, settings: Settings, store: Store, segmenter: Segmenter, reader: SpineReader | None,
                 catalog: Catalog):
        self.s = settings
        self.store = store
        self.segmenter = segmenter
        self.reader = reader
        self.catalog = catalog
        self.rule = None
        self.budgets: list[dict[str, Any]] = []  # every calibrated rule next to the default: the app's Strictness setting
        if settings.risk_model:
            from .risk import RiskRule
            self.rule = RiskRule.load(settings.risk_model)
            for path in sorted(Path(settings.risk_model).parent.glob("risk_crc_a*.json")):
                r = RiskRule.load(path)
                if r.model.w == self.rule.model.w and r.threshold is not None:  # same confidence model only
                    self.budgets.append({"alpha": r.alpha, "threshold": r.threshold})
            if not self.budgets and self.rule.threshold is not None:
                self.budgets = [{"alpha": self.rule.alpha, "threshold": self.rule.threshold}]

    async def run(self, job: Job, image: np.ndarray) -> None:
        pid = job.photo_id
        t_start = time.perf_counter()
        job.t0 = t_start
        try:
            polys = await asyncio.to_thread(self.segmenter.segment, image)
            run = {"versions": library_versions(),
                   "segmenter": self.segmenter.name, "reader": getattr(self.reader, "name", None),
                   "catalog": type(self.catalog).__name__, "image": [int(image.shape[1]), int(image.shape[0])],
                   "segment_ms": round((time.perf_counter() - t_start) * 1000),
                   "accept_score": self.s.accept_score, "accept_margin": self.s.accept_margin,
                   "accept_rule": ("calibrated" if self.rule else "hand-set"),
                   "risk_alpha": getattr(self.rule, "alpha", None), "risk_threshold": getattr(self.rule, "threshold", None),
                   "budgets": self.budgets}
            self.store.set_photo_meta(pid, run)
            layout = group_rows(polys)
            spines = [Spine(idx=i, polygon=p, row=r, order=o) for i, (p, (r, o)) in enumerate(zip(polys, layout))]
            for sp in spines:
                self.store.save_spine(pid, sp.idx, sp.to_dict())
            await job.emit({"type": "outlines", "spines": [sp.to_dict() for sp in spines], "run": run})

            sem = asyncio.Semaphore(self.s.lookup_concurrency)
            lookups: list[asyncio.Task] = []
            ordered = sorted(spines, key=lambda s: s.order)
            step = getattr(self.reader, "batch_size", 1) if hasattr(self.reader, "read_batch") else 1
            t_read = time.perf_counter()
            for i in range(0, len(ordered), step):  # one batch of spines at a time, in reading order
                await self._read_many(ordered[i:i + step], image, job, sem, lookups)
            run["read_ms"] = round((time.perf_counter() - t_read) * 1000)  # the whole reading phase
            await asyncio.gather(*lookups)
            run["total_ms"] = round((time.perf_counter() - t_start) * 1000)
            self.store.set_photo_meta(pid, run)
            self.store.set_photo_status(pid, "done")
            await job.emit({"type": "done", "count": len(spines), "run": run})
        except Exception as e:  # noqa: BLE001 - surfaced to the client, never swallowed
            log.exception("scan failed")
            self.store.set_photo_status(pid, "error")
            await job.emit({"type": "error", "message": str(e)})
        finally:
            await job.finish()

    async def _read_many(self, sps: list[Spine], image: np.ndarray, job: Job, sem: asyncio.Semaphore,
                         lookups: list[asyncio.Task]) -> None:
        """Read a batch of spines and hand each one on the moment its reading is final: the browser hears
        "reading" when a pass over some spines starts and a "spine" event per book as soon as it is read,
        and its catalogue lookup starts right away instead of after the whole batch."""
        if self.reader is None:
            for sp in sps:
                sp.status = "unread"
                await self._publish(job, sp)
            return
        t0 = time.perf_counter()
        crops = [await asyncio.to_thread(warp_spine, image, sp.polygon, 96, 1800, True) for sp in sps]
        handled: set[int] = set()
        name = getattr(self.reader, "name", "?")

        started: dict[int, float] = {}  # when each spine's reading first started (its first pass)

        async def finish(i: int, res) -> None:
            if i in handled:
                return
            handled.add(i)
            sp, now = sps[i], time.perf_counter()
            t_start = started.get(i, t0)
            sp.metrics.update(reader=name, rotation=res.rotation, raw=res.raw, tokens=res.tokens,
                              read_ms=round((now - t_start) * 1000), batch_size=len(sps),
                              t_read_start_ms=round((t_start - job.t0) * 1000),
                              t_read_done_ms=round((now - job.t0) * 1000))
            sp.text, sp.ocr_conf = res.text, res.conf
            sp.status = "read" if res.text else "unread"
            if sp.status == "read":
                await job.emit({"type": "spine", "spine": sp.to_dict(polygon=False)})  # read; catalogue next
                lookups.append(asyncio.create_task(self._lookup(sp, sem, job)))
            else:
                await self._publish(job, sp)

        async def announce(idx: list[int], rotation: str | None, t: float) -> None:
            for i in idx:
                started.setdefault(i, t)
            await job.emit({"type": "reading", "idx": [sps[i].idx for i in idx], "rotation": rotation})

        live = "on_result" in inspect.signature(getattr(self.reader, "read_batch", lambda: None)).parameters
        if live:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()
            put = lambda item: loop.call_soon_threadsafe(queue.put_nowait, item)  # noqa: E731
            work = asyncio.ensure_future(asyncio.to_thread(
                self.reader.read_batch, crops,
                on_result=lambda i, res: put(("result", i, res, time.perf_counter())),
                on_pass=lambda idx, rot: put(("pass", idx, rot, time.perf_counter()))))
            work.add_done_callback(lambda _: queue.put_nowait(None))
            while (item := await queue.get()) is not None:
                kind, a, b, t = item
                if kind == "pass":
                    await announce(a, b, t)
                else:
                    await finish(a, b)
            results = work.result()  # re-raises a reader error
            for i, res in enumerate(results):  # safety net: anything the hooks did not report
                await finish(i, res)
        elif hasattr(self.reader, "read_batch"):
            await announce(list(range(len(sps))), None, t0)
            for i, res in enumerate(await asyncio.to_thread(self.reader.read_batch, crops)):
                await finish(i, res)
        else:  # one spine at a time (RapidOCR): the progress is real spine by spine
            for i, c in enumerate(crops):
                await announce([i], None, time.perf_counter())
                await finish(i, await asyncio.to_thread(self.reader.read, c))

    async def _lookup(self, sp: Spine, sem: asyncio.Semaphore, job: Job) -> None:
        try:
            t0 = time.perf_counter()
            async with sem:
                books, trace = await self.catalog.search_traced(sp.text)
            sp.metrics.update(lookup_ms=round((time.perf_counter() - t0) * 1000), cache_hit=trace["cache_hit"],
                              calls=trace["calls"], accept_score=self.s.accept_score, accept_margin=self.s.accept_margin)
            d = decide(sp.text, books, self.s.accept_score, self.s.accept_margin, self.rule, sp.ocr_conf or 0.0)
            sp.status, sp.score = d.status, d.score
            sp.metrics.update(margin=round(d.margin, 1),
                              confidence=None if d.confidence is None else round(d.confidence, 4))
            sp.candidates = [{"book": b.to_dict(), "score": round(s, 1)} for b, s in d.candidates]
            sp.book = d.best if d.status == "confirmed" else None
            sp.metrics["matched_source"] = d.best.source if d.best and d.candidates else None
        except CatalogError as e:
            sp.status, sp.error = "failed", str(e)
        await self._publish(job, sp)

    async def _publish(self, job: Job, sp: Spine) -> None:
        sp.metrics["t_done_ms"] = round((time.perf_counter() - job.t0) * 1000)
        self.store.save_spine(job.photo_id, sp.idx, sp.to_dict())
        await job.emit({"type": "spine", "spine": sp.to_dict(polygon=False)})


def apply_correction(store: Store, photo_id: str, idx: int, book: Book) -> dict[str, Any]:
    data = next((d for d in store.load_spines(photo_id) if d["idx"] == idx), None)
    if data is None:
        raise KeyError(idx)
    sp = Spine.from_dict(data)
    sp.book, sp.status, sp.score, sp.error = book, "corrected", 100.0, None
    store.save_spine(photo_id, idx, sp.to_dict())
    return sp.to_dict(polygon=False)
