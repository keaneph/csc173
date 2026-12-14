"""Score a segmenter on a public COCO-format book-spine dataset (outlines only, no titles).

Why: hand-labelling is slow, and public sets hold hundreds of labelled shelves. They label where each spine is, not
what it says, so they test the segmentation stage (hypotheses H1 and H2) and nothing else.

Run:  python -m tools.benchmark_coco IMAGES_DIR ANNOTATIONS.json [--segmenter classical|sam3] [--tiles 1]
                                       [--limit 100] [--seed 0] [--max-side 3200] [--out results.json]

Reports recall at IoU 0.5 (share of true spines matched one-to-one by a predicted outline), false outlines per
photo, seconds per photo, and a 95% bootstrap interval that resamples PHOTOS (spines in one photo are not
independent). --limit takes a seeded random sample so the same subset can be re-run exactly.
Only polygon annotations are read; run-length-encoded masks are skipped and counted.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from app.segment import make_segmenter
from tools.evaluate import match_spines


def load_coco(images_dir: Path, ann_path: Path, limit: int | None, seed: int):
    """Returns (items, skipped_rle) where items = [(path, [{"polygon": [[x, y], ...]}, ...]), ...]."""
    data = json.loads(ann_path.read_text())
    files = {im["id"]: im["file_name"] for im in data["images"]}
    per_image: dict[int, list[dict]] = {}
    skipped = 0
    for a in data["annotations"]:
        seg = a.get("segmentation")
        if not isinstance(seg, list) or not seg:  # run-length encoding or empty: not supported
            skipped += 1
            continue
        part = max(seg, key=len)
        if len(part) < 6:
            skipped += 1
            continue
        pts = np.asarray(part, float).reshape(-1, 2).tolist()
        per_image.setdefault(a["image_id"], []).append({"polygon": pts})
    ids = sorted(i for i in per_image if i in files)
    if limit and limit < len(ids):
        rng = np.random.default_rng(seed)
        ids = sorted(rng.choice(ids, size=limit, replace=False).tolist())
    return [(images_dir / Path(files[i]).name if not (images_dir / files[i]).exists() else images_dir / files[i],
             per_image[i]) for i in ids], skipped


def score(items, segmenter, max_side: int = 3200, seed: int = 0) -> dict:
    rows = []
    for path, truth in items:
        img = cv2.imread(str(path))
        if img is None:
            continue
        scale = min(1.0, max_side / max(img.shape[:2]))
        if scale < 1.0:  # the same downscale the app applies on upload
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        scaled = [{"polygon": (np.asarray(t["polygon"]) * scale).tolist()} for t in truth]
        t0 = time.perf_counter()
        pred = segmenter.segment(img)
        secs = time.perf_counter() - t0
        matched = match_spines(pred, scaled, img.shape[:2])
        rows.append((len(scaled), len(matched), len(pred) - len(matched), secs))
    if not rows:
        raise SystemExit("no usable photos")
    arr = np.asarray(rows, float)
    truth_n, hit_n = arr[:, 0], arr[:, 1]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(1000):
        idx = rng.integers(0, len(arr), len(arr))
        boots.append(hit_n[idx].sum() / max(truth_n[idx].sum(), 1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"photos": len(arr), "spines": int(truth_n.sum()),
            "recall@0.5": round(float(hit_n.sum() / truth_n.sum()), 4),
            "recall_ci95": [round(float(lo), 4), round(float(hi), 4)],
            "false_outlines_per_photo": round(float(arr[:, 2].mean()), 2),
            "seconds_per_photo": round(float(arr[:, 3].mean()), 2), "max_side": max_side, "seed": seed}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", type=Path)
    ap.add_argument("annotations", type=Path)
    ap.add_argument("--segmenter", default="classical")
    ap.add_argument("--tiles", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-side", type=int, default=3200)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    items, skipped = load_coco(a.images, a.annotations, a.limit, a.seed)
    result = score(items, make_segmenter(a.segmenter, a.tiles), a.max_side, a.seed)
    result.update(segmenter=a.segmenter, tiles=a.tiles, skipped_annotations=skipped)
    print(json.dumps(result, indent=2))
    if a.out:
        a.out.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
