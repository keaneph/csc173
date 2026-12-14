"""FastAPI app: upload a photo, stream the scan, serve the shelf, accept corrections."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

from .catalog import Catalog, CatalogError, FakeCatalog, OpenLibraryCatalog
from .config import Settings
from .models import Book
from .ocr import SpineReader
from .reader import make_reader
from .pipeline import Job, Pipeline, apply_correction
from .segment import Segmenter, make_segmenter
from .store import Store

log = logging.getLogger("shelf")


class BookIn(BaseModel):
    key: str
    title: str
    authors: list[str] = []
    year: int | None = None
    cover_url: str | None = None
    pages: int | None = None
    subjects: list[str] = []
    source: str = "openlibrary"


def decode_image(data: bytes, max_side: int) -> np.ndarray:
    """Bytes to BGR, honouring phone EXIF rotation, downscaled so the long side is <= max_side."""
    try:
        pil = Image.open(io.BytesIO(data))
        pil = ImageOps.exif_transpose(pil).convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, "That file is not an image the server can read") from e
    scale = max_side / max(pil.size)
    if scale < 1:
        pil = pil.resize((round(pil.width * scale), round(pil.height * scale)), Image.LANCZOS)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def create_app(settings: Settings | None = None, *, segmenter: Segmenter | None = None,
               reader: SpineReader | None | bool = True, catalog: Catalog | None = None) -> FastAPI:
    """Build the app. Tests pass fakes; `reader=False` disables OCR."""
    cfg = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        (cfg.data_dir / "photos").mkdir(exist_ok=True)
        store = Store(cfg.data_dir / "shelf.db")
        cat = catalog
        if cat is None:
            if cfg.catalog == "fake":
                cat = FakeCatalog()
            elif cfg.catalog == "local":
                from .local_catalog import LocalCatalog
                cat = LocalCatalog(cfg.catalog_db)
            else:
                cat = OpenLibraryCatalog(store, cfg.contact_email, cfg.google_books_key, cfg.cache_ttl_days)
        if reader is True:
            rd = make_reader(cfg.reader, cfg.min_ocr_conf, cfg.qwen_model, cfg.qwen_batch, cfg.qwen_max_side)
        else:
            rd = reader or None
        app.state.store = store
        app.state.jobs = {}
        app.state.pipeline = Pipeline(cfg, store, segmenter or make_segmenter(cfg.segmenter, cfg.tiles), rd, cat)
        app.state.tasks = set()
        yield
        if hasattr(cat, "aclose"):
            await cat.aclose()

    app = FastAPI(title="Shelf Scanner", lifespan=lifespan)

    def photo_path(pid: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{12}", pid):  # ids are uuid4().hex[:12]; anything else never reaches the disk
            raise HTTPException(404, "No such photo")
        return cfg.data_dir / "photos" / f"{pid}.jpg"

    async def ingest(data: bytes) -> dict[str, Any]:
        if len(data) > cfg.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"Photo is larger than {cfg.max_upload_mb} MB")
        store: Store = app.state.store
        sha = hashlib.sha256(data).hexdigest()
        existing = store.find_photo_by_hash(sha)
        if existing and existing["status"] == "done":  # same photo again: reuse the finished scan
            return {"photo_id": existing["id"], "width": existing["width"], "height": existing["height"],
                    "cached": True}
        if existing:  # an earlier scan died half way: start over cleanly
            store.delete_photo(existing["id"])
        image = await asyncio.to_thread(decode_image, data, cfg.max_side_px)
        h, w = image.shape[:2]
        pid = uuid.uuid4().hex[:12]
        await asyncio.to_thread(cv2.imwrite, str(photo_path(pid)), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        store.add_photo(pid, sha, w, h, app.state.pipeline.segmenter.name)
        job = Job(pid)
        app.state.jobs[pid] = job
        task = asyncio.create_task(app.state.pipeline.run(job, image))
        app.state.tasks.add(task)
        task.add_done_callback(app.state.tasks.discard)
        return {"photo_id": pid, "width": w, "height": h, "cached": False}

    @app.post("/api/scan")
    async def scan(file: UploadFile = File(...)):
        data = await file.read(cfg.max_upload_mb * 1024 * 1024 + 1)
        return await ingest(data)

    @app.post("/api/demo")
    async def demo():
        if not cfg.demo:
            raise HTTPException(404, "Demo mode is off (set SHELF_CATALOG=fake)")
        path = cfg.samples_dir / "demo_shelf.jpg"
        if not path.exists():
            raise HTTPException(404, "samples/demo_shelf.jpg is missing; run: python -m tools.make_demo")
        return await ingest(path.read_bytes())

    @app.get("/api/photos/{pid}/image")
    async def image(pid: str):
        path = photo_path(pid)
        if not path.exists():
            raise HTTPException(404, "No such photo")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/api/photos/{pid}/events")
    async def events(pid: str):
        """Server-sent events: 'outlines' first, then one 'spine' per identified book, then 'done'."""
        store: Store = app.state.store
        photo = store.get_photo(pid)
        if photo is None:
            raise HTTPException(404, "No such photo")
        job: Job | None = app.state.jobs.get(pid)

        async def gen():
            if job is not None:
                async for ev in job.stream():
                    yield f"data: {json.dumps(ev)}\n\n"
                return
            spines = store.load_spines(pid)  # finished earlier (or the server restarted): replay from SQLite
            run = json.loads(photo.get("meta") or "{}")
            yield f"data: {json.dumps({'type': 'outlines', 'spines': spines, 'run': run})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'count': len(spines), 'run': run})}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.post("/api/photos/{pid}/spines/{idx}/correct")
    async def correct(pid: str, idx: int, book: BookIn):
        store: Store = app.state.store
        if store.get_photo(pid) is None:
            raise HTTPException(404, "No such photo")
        try:
            return apply_correction(store, pid, idx, Book.from_dict(book.model_dump()))
        except KeyError:
            raise HTTPException(404, "No such spine") from None

    def metric_rows(pid: str) -> list[dict[str, Any]]:
        rows = []
        for sp in sorted(app.state.store.load_spines(pid), key=lambda d: d["order"]):
            m, book = sp.get("metrics", {}), (sp.get("book") or (sp["candidates"][0]["book"] if sp.get("candidates") else None) or {})
            calls = m.get("calls", [])
            read, look = m.get("read_ms"), m.get("lookup_ms")
            tokens = m.get("tokens") or 0
            rows.append({
                "n": sp["order"] + 1, "row": sp["row"] + 1, "status": sp["status"], "text_read": sp["text"],
                "title": book.get("title", ""), "authors": "; ".join(book.get("authors", []) or []),
                "matched_source": m.get("matched_source") or "", "score": sp["score"],
                "reader": m.get("reader", ""), "rotation": m.get("rotation", ""), "model_tokens": tokens,
                "read_ms": read, "lookup_ms": look,
                "spine_total_ms": (read or 0) + (look or 0),
                "tokens_per_s": round(tokens / (read / 1000), 1) if tokens and read else "",
                "cache_hit": m.get("cache_hit", ""), "catalogue_calls": len(calls),
                "openlibrary_calls": sum(c["source"] == "openlibrary" for c in calls),
                "googlebooks_calls": sum(c["source"] == "googlebooks" for c in calls),
                "catalogue_ms": sum(c["ms"] for c in calls),
                "t_read_start_ms": m.get("t_read_start_ms"), "t_read_done_ms": m.get("t_read_done_ms"),
                "t_done_ms": m.get("t_done_ms"),
                "model_reply": m.get("raw", ""), "queries": " || ".join(f'{c["source"]}:{c["query"]} ({c["n"]})' for c in calls),
            })
        return rows

    @app.get("/api/photos/{pid}/metrics.csv")
    async def metrics_csv(pid: str):
        if app.state.store.get_photo(pid) is None or not pid.isalnum():
            raise HTTPException(404, "No such photo")
        import csv

        rows = metric_rows(pid)
        buf = io.StringIO()
        if rows:
            w = csv.DictWriter(buf, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="shelf-{pid}-metrics.csv"'})

    @app.get("/api/photos/{pid}/metrics.json")
    async def metrics_json(pid: str):
        photo = app.state.store.get_photo(pid)
        if photo is None or not pid.isalnum():
            raise HTTPException(404, "No such photo")
        spines = [{k: v for k, v in d.items() if k != "polygon"} for d in app.state.store.load_spines(pid)]
        return {"run": json.loads(photo.get("meta") or "{}"), "spines": spines}

    @app.get("/api/search")
    async def search(q: str):
        """Manual title search for correcting a spine: returns up to 8 catalogue books."""
        q = q.strip()
        if len(q) < 2 or len(q) > 200:
            raise HTTPException(400, "Type at least two characters")
        try:
            books = await app.state.pipeline.catalog.search(q)
        except CatalogError as e:
            raise HTTPException(502, str(e)) from e
        return [b.to_dict() for b in books[:8]]

    @app.get("/api/health")
    async def health():
        p: Pipeline = app.state.pipeline
        return {"ok": True, "segmenter": p.segmenter.name, "ocr": p.reader is not None, "reader": getattr(p.reader, "name", None),
                "catalog": type(p.catalog).__name__}

    if cfg.web_dir.exists():
        app.mount("/", StaticFiles(directory=cfg.web_dir, html=True), name="web")
    return app


def app_factory() -> FastAPI:  # for: uvicorn app.main:app_factory --factory
    return create_app()
