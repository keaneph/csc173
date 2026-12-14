"""Make labelling fast: segment a photo, number every spine on a preview, write a JSON to check and fill in.

    python -m tools.label photos/shelf1.jpg --shelf kitchen-left [--segmenter sam3] [--tiles 2]
           [--prefill --reader qwen --catalog-db data/catalog.db]

Writes photos/shelf1.json and photos/shelf1_numbered.jpg. For each spine, fill in or check:
  title, author   as printed on the spine
  work            Open Library work key (/works/OL...W), or "none" if the book is not in the catalogue
  legible         false if a person could not read the title at this photo's resolution
  tags            any of: tilt, occluded, glare, decorative, thin, non_english
Delete entries that are not books; add missing spines with their polygon. With --prefill the system's own read and
top candidate are written in as suggestions ("check": true): a person must confirm every one, and the labelling
protocol requires checking against the photo, not trusting the suggestion. Labels are frozen (tools.freeze) before
any test run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import cv2
import numpy as np

from app.geometry import group_rows, warp_spine
from app.segment import make_segmenter

TAGS = ("tilt", "occluded", "glare", "decorative", "thin", "non_english")


def blank_entry(n: int, poly) -> dict:
    return {"n": n, "polygon": [[round(float(px), 1), round(float(py), 1)] for px, py in poly], "title": "",
            "author": "", "work": "", "legible": True, "tags": []}


def prefill(entries: list[dict], image, reader, catalog) -> None:
    from app.matcher import decide
    crops = [warp_spine(image, e["polygon"], 96, 1800, True) for e in entries]
    reads = reader.read_batch(crops) if hasattr(reader, "read_batch") else [reader.read(c) for c in crops]
    for e, res in zip(entries, reads):
        e["suggested_read"] = res.text
        if res.text:
            d = decide(res.text, asyncio.run(catalog.search(res.text)))
            if d.candidates:
                b = d.candidates[0][0]
                e.update(title=b.title.split(":")[0], author=(b.authors or [""])[0], work=b.key, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo", type=Path)
    ap.add_argument("--shelf", default=None, help="physical shelf id; photos of the same shelf share it")
    ap.add_argument("--segmenter", default="classical")
    ap.add_argument("--tiles", type=int, default=1)
    ap.add_argument("--prefill", action="store_true")
    ap.add_argument("--reader", default="rapidocr")
    ap.add_argument("--catalog-db", type=Path, default=Path("data/catalog.db"))
    a = ap.parse_args()
    out_json = a.photo.with_suffix(".json")
    if out_json.exists():
        raise SystemExit(f"{out_json} exists; refusing to overwrite a label file")
    image = cv2.imread(str(a.photo))
    polys = make_segmenter(a.segmenter, a.tiles).segment(image)
    layout = group_rows(polys)
    order = sorted(range(len(polys)), key=lambda i: layout[i][1])  # reading order
    vis = image.copy()
    entries = []
    for n, i in enumerate(order, 1):
        pts = np.round(np.asarray(polys[i])).astype(np.int32)
        cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
        x, y = int(pts[:, 0].min()) + 4, int(pts[:, 1].min()) + 28
        cv2.putText(vis, str(n), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
        cv2.putText(vis, str(n), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        entries.append(blank_entry(n, polys[i]))
    if a.prefill:
        from app.config import Settings
        from app.local_catalog import LocalCatalog
        from app.reader import make_reader
        cfg = Settings.from_env()
        prefill(entries, image, make_reader(a.reader, cfg.min_ocr_conf, cfg.qwen_model, cfg.qwen_batch,
                                            cfg.qwen_max_side), LocalCatalog(a.catalog_db))
    out_json.write_text(json.dumps({"shelf": a.shelf or a.photo.stem, "tags_allowed": list(TAGS),
                                    "books": entries}, indent=1))
    out_img = a.photo.with_name(a.photo.stem + "_numbered.jpg")
    cv2.imwrite(str(out_img), vis)
    print(f"{len(entries)} spines. Check every entry in {out_json} against {out_img}")


if __name__ == "__main__":
    main()
