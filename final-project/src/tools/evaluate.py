"""Measure the pipeline against hand-labelled photos, including the oracle-substitution rows (experiment E1).

Label layout:  DIR/photo1.jpg + DIR/photo1.json   (or a JSON with "image": "/path/to/photo.jpg", as
               tools.library_dataset writes; a book may give "anchor_norm" (OCR line polygons, 0..1 coordinates)
               instead of "polygon": it is then found by an outline covering at least half of that anchor)
  {"shelf": "kitchen-left",                      # physical shelf id: splits and bootstrap use it (default: photo name)
   "books": [{"polygon": [[x, y], ...], "title": "Dune", "author": "Frank Herbert",
              "work": "/works/OL893415W",       # catalogue key; "none" = not in the catalogue; omit = match by title
              "legible": true, "tags": ["tilt"]}]}

Run:
  python -m tools.evaluate DIR --mode O0 --out runs/o0.jsonl            # full system
  python -m tools.evaluate DIR --mode O1 ...                            # true outlines, system warp + read
  python -m tools.evaluate DIR --mode O2 ...                            # true outlines, no warp
  python -m tools.evaluate DIR --mode O3 ...                            # true outlines, true text (matching ceiling)
  python -m tools.evaluate DIR --mode R1 ...                            # predicted outlines, true text (reverse order)
  python -m tools.evaluate DIR --mode T ...                             # text only: true title + author -> matcher
  python -m tools.evaluate DIR --mode C ...                             # text only: label's "ocr_text" (e.g. the
                                                                        #   Library Dataset's commercial OCR) -> matcher
  python -m tools.evaluate DIR --mode O0 --no-warp ...                  # ablation A3
  python -m tools.evaluate --synthetic --mode O0                        # sanity check on generated shelves

Options: --segmenter classical|sam3  --tiles N  --reader rapidocr|qwen|paddlevl  --catalog local|openlibrary|fake
         --catalog-db data/catalog.db  --risk-model risk.json  --split dev|calib|test (needs --splits splits.json)

Writes one JSON line per decision (the records tools.calibrate and tools.compare read) and prints the summary.
The summary also reports catalogue coverage (row O4): the share of labelled books present in the snapshot.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from app.catalog import FakeCatalog, OpenLibraryCatalog
from app.config import Settings
from app.demo import make_demo_shelf
from app.geometry import iou, warp_spine
from app.matcher import decide, normalize
from app.ocr import OcrResult
from app.store import Store
from tools.stats import cluster_bootstrap, first_failure, set_level, summarise, wrong_confident, zero_tap

MODES = {
    "O0": dict(true_outlines=False, warp=True, true_text=False),
    "O1": dict(true_outlines=True, warp=True, true_text=False),
    "O2": dict(true_outlines=True, warp=False, true_text=False),
    "O3": dict(true_outlines=True, warp=True, true_text=True),
    "R1": dict(true_outlines=False, warp=True, true_text=True),
    "T": dict(text_only="truth"),
    "C": dict(text_only="ocr_text"),
}


def coverage(pred, anchor: list, size: tuple[int, int]) -> float:
    """Share of the anchor (a book's OCR line polygons, pixels) that the predicted outline covers."""
    h, w = size
    pts = np.round(np.asarray(pred)).astype(np.int32)
    anc = [np.round(np.asarray(a)).astype(np.int32) for a in anchor]
    allp = np.vstack([pts] + anc)
    x0, y0 = np.maximum(allp.min(0), 0)
    x1, y1 = np.minimum(allp.max(0), [w - 1, h - 1])
    if x1 < x0 or y1 < y0:
        return 0.0
    off = np.array([x0, y0], np.int32)
    mp = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    ma = np.zeros_like(mp)
    cv2.fillPoly(mp, [pts - off], 1)
    cv2.fillPoly(ma, [a - off for a in anc], 1)
    area = int(ma.sum())
    return int(np.logical_and(mp, ma).sum()) / area if area else 0.0


def _overlap(p, t, size) -> float:
    return coverage(p, t["anchor"], size) if "anchor" in t else iou(p, t["polygon"], size)


def match_spines(pred: list, truth: list, size: tuple[int, int], thr: float = 0.5) -> dict[int, int]:
    """Greedy one-to-one match, best overlap first (IoU with an outline, or coverage of an anchor).
    Returns {truth index: predicted index}."""
    pairs = sorted(((_overlap(p, t, size), pi, ti) for pi, p in enumerate(pred) for ti, t in enumerate(truth)),
                   reverse=True)
    out, used_p = {}, set()
    for v, pi, ti in pairs:
        if v < thr:
            break
        if ti not in out and pi not in used_p:
            out[ti] = pi
            used_p.add(pi)
    # Anchors (OCR text lines) only roughly mark a spine: a second, purely geometric pass at a lower bar pairs
    # what is left, so an outline that clearly sits on a book's text is not scored as both a miss and an invention.
    if any("anchor" in t for t in truth):
        for v, pi, ti in pairs:
            if v < 0.2:
                break
            if "anchor" in truth[ti] and ti not in out and pi not in used_p:
                out[ti] = pi
                used_p.add(pi)
    return out


def axis_crop(image: np.ndarray, poly) -> np.ndarray:
    """The no-rectification baseline: the upright bounding box of the outline, nothing straightened."""
    pts = np.asarray(poly)
    h, w = image.shape[:2]
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    crop = image[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
    return crop if crop.size else np.zeros((8, 8, 3), np.uint8)


def title_cer(title: str, read: str) -> float | None:
    """Edit distance between the true title and the best-aligned stretch of the read text, over title length."""
    want = normalize(title)
    if not want:
        return None
    got = normalize(read)
    if not got:
        return 1.0
    al = fuzz.partial_ratio_alignment(want, got)
    window = got[al.dest_start:al.dest_end] if al else ""
    return min(Levenshtein.distance(want, window), len(want)) / len(want)


class Truth:
    """How a labelled book is recognised as matched: by catalogue key when labelled, else by title."""

    def __init__(self, book: dict, catalog):
        self.title = book.get("title", "")
        self.author = book.get("author", "")
        work = book.get("work")
        self.by_title = work is None or work == ""
        self.in_catalogue = work not in ("none", "None", None) or self.by_title
        resolve = getattr(catalog, "resolve", None)
        self.key = (resolve(work) if resolve else work) if (work and work not in ("none", "None")) else None
        if self.key and hasattr(catalog, "has") and not catalog.has(self.key):
            self.in_catalogue = False  # labelled against a work missing from this snapshot

    def is_book(self, book) -> bool:
        if book is None:
            return False
        if self.by_title:
            return normalize(book.title.split(":")[0]) == normalize(self.title.split(":")[0])
        return self.key is not None and book.key == self.key


def _read_all(reader, crops: list[np.ndarray]) -> list[OcrResult]:
    if not crops:
        return []
    if hasattr(reader, "read_batch"):
        return reader.read_batch(crops)
    return [reader.read(c) for c in crops]


def prepare(image, books, max_side: int = 3200):
    """Read the image if given a path, apply the app's upload downscale, and put every label in pixels."""
    if not isinstance(image, np.ndarray):
        image = cv2.imread(str(image))
        if image is None:
            raise FileNotFoundError(image)
    scale = min(1.0, max_side / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = image.shape[:2]
    out = []
    for b in books:
        b = dict(b)
        if "polygon" in b and scale < 1:
            b["polygon"] = (np.asarray(b["polygon"], float) * scale).tolist()
        if "anchor_norm" in b:
            b["anchor"] = [(np.asarray(a, float) * [w, h]).tolist() for a in b["anchor_norm"]]
        out.append(b)
    return image, out


async def evaluate_text_only(photo: str, shelf: str, books, catalog, cfg, mode: str, rule=None) -> list[dict]:
    """Rows T and C: no image at all. T feeds the true title + author (the matching ceiling); C feeds the label's
    own OCR text (on the Library Dataset: the commercial OCR the authors used), i.e. a third reader."""
    field = MODES[mode]["text_only"]
    records = []
    for b in books:
        if b.get("ignore"):
            continue
        tr = Truth(b, catalog)
        text = f"{b.get('title', '')} {b.get('author', '')}".strip() if field == "truth" else (b.get(field) or "")
        found = await catalog.search(text) if text else []
        conf = 1.0 if field == "truth" else 0.8
        d = decide(text, found, cfg.accept_score, cfg.accept_margin, rule, conf)
        top1 = d.candidates[0][0] if d.candidates else None
        accepted = d.status == "confirmed"
        r = {"photo": photo, "shelf": shelf, "mode": mode, "truth": True, "found": True, "true_title": tr.title,
             "true_key": tr.key or (normalize(tr.title) if tr.by_title else None), "in_catalogue": tr.in_catalogue,
             "legible": b.get("legible", True), "tags": b.get("tags", []), "read": text, "reader_conf": conf,
             "cer": title_cer(tr.title, text), "score": d.score, "margin": d.margin, "conf": d.confidence,
             "top1_key": top1.key if top1 else None, "top1_title": top1.title if top1 else None,
             "top1_correct": bool(tr.in_catalogue and tr.is_book(top1)), "accepted": accepted,
             "pred_key": (top1.key if not tr.by_title else normalize(top1.title.split(":")[0])) if (accepted and top1) else None}
        r["correct"] = bool(accepted and tr.in_catalogue and tr.is_book(top1))
        r["first_failure"] = first_failure(r)
        records.append(r)
    return records


async def evaluate_photo(photo: str, shelf: str, image, books, segmenter, reader, catalog, cfg, mode: str,
                         warp: bool | None = None, rule=None, cached: dict | None = None) -> tuple[list[dict], dict]:
    m = MODES[mode]
    if "text_only" in m:
        t0 = time.perf_counter()
        recs = await evaluate_text_only(photo, shelf, books, catalog, cfg, mode, rule)
        return recs, {"segment_s": 0.0, "read_s": 0.0, "match_s": time.perf_counter() - t0,
                      "total_s": time.perf_counter() - t0}
    image_path = None if isinstance(image, np.ndarray) else image
    image, books = prepare(image, books, cfg.max_side_px)
    if m["true_outlines"] and any("polygon" not in b for b in books):
        raise SystemExit(f"mode {mode} needs true outlines, but {photo} only has anchors (use O0, R1, T or C)")
    use_warp = m["warp"] if warp is None else warp
    h, w = image.shape[:2]
    truths = [Truth(b, catalog) for b in books]
    t0 = time.perf_counter()
    if m["true_outlines"]:
        pred = [b["polygon"] for b in books]
        matched = {i: i for i in range(len(books))}
        seg_s = 0.0
    else:
        if cached is not None and photo in cached:  # outlines from phase 1 (see segment_all)
            pred, seg_s = cached[photo]["polys"], cached[photo]["seconds"]
        else:
            pred = segmenter.segment(image)
            seg_s = time.perf_counter() - t0
        matched = match_spines(pred, books, (h, w))
    inv = {pi: ti for ti, pi in matched.items()}
    t1 = time.perf_counter()
    if m["true_text"]:
        reads = [OcrResult(f"{books[inv[pi]]['title']} {books[inv[pi]].get('author', '')}".strip(), 1.0, "oracle")
                 if pi in inv else OcrResult("", 0.0, "oracle") for pi in range(len(pred))]
    else:
        crops = [(warp_spine(image, p, 96, 1800, True) if use_warp else axis_crop(image, p)) for p in pred]
        reads = _read_all(reader, crops)
    read_s = time.perf_counter() - t1
    t2 = time.perf_counter()
    records = []
    for pi, res in enumerate(reads):
        books_found = await catalog.search(res.text) if res.text else []
        d = decide(res.text, books_found, cfg.accept_score, cfg.accept_margin, rule, res.conf)
        accepted = d.status == "confirmed"
        ti = inv.get(pi)
        if ti is not None and books[ti].get("ignore"):
            continue  # an outline on an unidentified spine: not scored
        tr = truths[ti] if ti is not None else None
        top1 = d.candidates[0][0] if d.candidates else None
        rec = {
            "photo": photo, "shelf": shelf, "mode": mode, "truth": ti is not None, "found": True,
            "true_title": tr.title if tr else None, "true_key": (tr.key or (normalize(tr.title) if tr.by_title else None)) if tr else None,
            "in_catalogue": tr.in_catalogue if tr else True,
            "legible": books[ti].get("legible", True) if tr else True, "tags": books[ti].get("tags", []) if tr else [],
            "read": res.text, "reader_conf": res.conf, "cer": title_cer(tr.title, res.text) if tr else None,
            "score": d.score, "margin": d.margin, "conf": d.confidence,
            "top1_key": top1.key if top1 else None, "top1_title": top1.title if top1 else None,
            "top1_correct": bool(tr and tr.in_catalogue and tr.is_book(top1)),
            "accepted": accepted,
            "pred_key": (top1.key if not (tr and tr.by_title) else normalize(top1.title.split(":")[0])) if (accepted and top1) else None,
        }
        rec["correct"] = bool(accepted and tr is not None and tr.in_catalogue and tr.is_book(top1))
        rec["pred_index"] = pi
        if tr is None:  # keep the outline of unmatched ones, so tools.audit can show them to a person
            rec["polygon"] = [[round(float(x)), round(float(y))] for x, y in pred[pi]]
            rec["image_path"] = str(image_path) if image_path else None
        records.append(rec)
    for ti, tr in enumerate(truths):  # labelled spines with no outline
        if ti not in matched and not books[ti].get("ignore"):
            records.append({"photo": photo, "shelf": shelf, "mode": mode, "truth": True, "found": False,
                            "true_title": tr.title, "true_key": tr.key or (normalize(tr.title) if tr.by_title else None),
                            "in_catalogue": tr.in_catalogue, "legible": books[ti].get("legible", True),
                            "tags": books[ti].get("tags", []), "read": "", "reader_conf": 0.0, "cer": None,
                            "score": 0.0, "margin": 0.0, "conf": None, "top1_key": None, "top1_title": None,
                            "top1_correct": False, "accepted": False, "pred_key": None, "correct": False})
    photo_keys = {r["true_key"] for r in records if r["truth"] and r.get("true_key")}
    for r in records:
        if r["truth"]:
            r["first_failure"] = first_failure(r)
        elif r["accepted"]:  # an outline that matches no labelled spine but was named anyway
            r["spurious_kind"] = "duplicate" if r.get("pred_key") in photo_keys else "invented"
    timing = {"segment_s": seg_s, "read_s": read_s, "match_s": time.perf_counter() - t2,
              "total_s": time.perf_counter() - t0}
    return records, timing


def free_gpu() -> None:
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def segment_all(items, segmenter, cfg, cache_path: Path | None = None, signature: str = "") -> dict:
    """Phase 1: outline every photo and keep the result, so the segmenter can leave the GPU before the reader
    loads (SAM 3 + Qwen3-VL together do not fit a 15 GB T4). With cache_path, outlines are saved and reused by
    later runs with the same segmenter settings (e.g. the three rotation runs)."""
    cache: dict = {}
    if cache_path and cache_path.exists():
        data = json.loads(cache_path.read_text())
        if data.get("signature") == signature:
            cache = data["photos"]
    todo = [it for it in items if it[0] not in cache]
    for n, (photo, _shelf, image, books) in enumerate(todo, 1):
        img, _ = prepare(image, books, cfg.max_side_px)
        t0 = time.perf_counter()
        polys = segmenter.segment(img)
        cache[photo] = {"polys": [[[float(x), float(y)] for x, y in p] for p in polys],
                        "seconds": time.perf_counter() - t0}
        print(f"  segmented {n}/{len(todo)}: {photo} ({len(polys)} outlines)", file=sys.stderr)
        if cache_path and (n % 10 == 0 or n == len(todo)):  # survives a Colab disconnect
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps({"signature": signature, "photos": cache}))
    return cache


async def evaluate(items, segmenter, reader, catalog, cfg, mode="O0", warp=None, rule=None, cached=None):
    records, timings = [], []
    for photo, shelf, image, books in items:
        recs, t = await evaluate_photo(photo, shelf, image, books, segmenter, reader, catalog, cfg, mode, warp, rule,
                                       cached)
        records += recs
        timings.append(t)
    return records, timings


def report(records: list[dict], timings: list[dict]) -> dict:
    out = summarise(records)
    out.update(set_level(records))
    for name, fn in (("zero_tap_correct", zero_tap), ("wrong_confident_rate", wrong_confident)):
        p, lo, hi = cluster_bootstrap(records, fn)
        out[f"{name}_ci95"] = [round(lo, 4), round(hi, 4)]
    if timings:
        for k in timings[0]:
            out[f"seconds_{k}_per_photo"] = round(float(np.mean([t[k] for t in timings])), 3)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def load_dir(path: Path, split: str | None = None, splits: dict | None = None):
    """Labelled photos as (photo, shelf, image path, books). Images load lazily, so text-only modes never read them.

    splits: {shelf: split} from tools.split, or {"key": "section", "assign": {section: split}}."""
    key, assign = "shelf", splits
    if splits and "assign" in splits:
        key, assign = splits.get("key", "shelf"), splits["assign"]
    items = []
    for label in sorted(path.glob("*.json")):
        try:
            data = json.loads(label.read_text())
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict) or "books" not in data:
            continue  # splits.json, FROZEN.json, unlocated.json ...
        img = Path(data["image"]) if data.get("image") else next(
            (label.with_suffix(ext) for ext in (".jpg", ".jpeg", ".png", ".JPG") if label.with_suffix(ext).exists()), None)
        if img is None:
            continue
        shelf = data.get("shelf") or label.stem
        if split and assign is not None and assign.get(data.get(key) or (shelf if key == "shelf" else "")) != split:
            continue
        books = [bk for bk in data["books"] if bk.get("title", "").strip() or bk.get("work") == "none" or bk.get("ignore")]
        if books:
            items.append((img.name, shelf, img, books))
    return items


def synthetic_items():
    items = []
    fake = FakeCatalog()
    keys = {b.title: b.key for b in fake.books}
    for seed in range(1, 6):
        img, titles, boxes = make_demo_shelf(seed=seed, return_boxes=True)
        books = [{"polygon": b, "title": t, "work": keys.get(t)} for b, t in zip(boxes, titles)]
        items.append((f"synthetic{seed}", f"shelf{seed}", img, books))
    return items


def make_catalog(kind: str, cfg: Settings, db: Path | None, email: str | None):
    if kind == "fake":
        return FakeCatalog()
    if kind == "local":
        from app.local_catalog import LocalCatalog
        return LocalCatalog(db or cfg.catalog_db)
    return OpenLibraryCatalog(Store(cfg.data_dir / "eval.db"), email)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="?", type=Path)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--mode", default="O0", choices=sorted(MODES))
    ap.add_argument("--no-warp", action="store_true", help="ablation A3: axis-aligned crops instead of the warp")
    ap.add_argument("--segmenter", default="classical")
    ap.add_argument("--tiles", type=int, default=1)
    ap.add_argument("--reader", default="rapidocr")
    ap.add_argument("--catalog", default="local")
    ap.add_argument("--catalog-db", type=Path, default=None)
    ap.add_argument("--email", default=None, help="contact email for the live Open Library API")
    ap.add_argument("--risk-model", type=Path, default=None, help="calibrated accept rule from tools.calibrate")
    ap.add_argument("--splits", type=Path, default=None, help="JSON {shelf: dev|calib|test} from tools.split")
    ap.add_argument("--split", default=None)
    ap.add_argument("--out", type=Path, default=None, help="write one JSON line per decision here")
    ap.add_argument("--limit", type=int, default=None, help="only the first N photos (smoke tests)")
    ap.add_argument("--seg-cache", type=Path, default=None,
                    help="save / reuse outlines here (same segmenter, tiles and size), e.g. runs/seg_sam3.json")
    a = ap.parse_args()
    cfg = Settings.from_env()
    if a.synthetic:
        items, a.catalog = synthetic_items(), "fake"
    elif a.dir:
        splits = json.loads(a.splits.read_text()) if a.splits else None
        items = load_dir(a.dir, a.split, splits)[: a.limit or None]
    else:
        ap.error("give a labelled directory or --synthetic")
    if not items:
        print("no labelled photos found (need photo.jpg + photo.json)", file=sys.stderr)
        return 1
    from app.reader import make_reader
    from app.segment import make_segmenter

    m = MODES[a.mode]
    needs_reader = "text_only" not in m and not m["true_text"]
    needs_seg = "text_only" not in m and not m["true_outlines"]
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation on the T4
    cached = None
    segmenter = None
    if needs_seg:
        sig = f"{a.segmenter}|tiles={a.tiles}|max_side={cfg.max_side_px}"
        cache_ok = a.seg_cache and a.seg_cache.exists() and json.loads(a.seg_cache.read_text()).get("signature") == sig
        names = {it[0] for it in items}
        if not (cache_ok and names <= set(json.loads(a.seg_cache.read_text())["photos"])):
            seg = make_segmenter(a.segmenter, a.tiles)
            cached = segment_all(items, seg, cfg, a.seg_cache, sig)
            del seg
            free_gpu()  # the segmenter leaves the GPU before the reader loads
        else:
            cached = json.loads(a.seg_cache.read_text())["photos"]
    reader = make_reader(a.reader, cfg.min_ocr_conf, cfg.qwen_model, cfg.qwen_batch, cfg.qwen_max_side) if needs_reader else None
    catalog = make_catalog(a.catalog, cfg, a.catalog_db, a.email)
    rule = None
    if a.risk_model:
        from app.risk import RiskRule
        rule = RiskRule.load(a.risk_model)
    records, timings = asyncio.run(evaluate(items, segmenter, reader, catalog, cfg, a.mode,
                                            False if a.no_warp else None, rule, cached))
    run = {"mode": a.mode, "no_warp": a.no_warp, "segmenter": a.segmenter if needs_seg else "oracle",
           "tiles": a.tiles, "reader": a.reader if needs_reader else "oracle", "catalog": a.catalog,
           "catalog_meta": getattr(catalog, "meta", {}), "accept_rule": "calibrated" if rule else "hand-set",
           "split": a.split}
    result = {"run": run, **report(records, timings)}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("w") as f:
            for r in records:
                f.write(json.dumps({**r, "run": run}) + "\n")
        a.out.with_suffix(".summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
