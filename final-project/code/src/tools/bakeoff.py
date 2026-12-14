"""Which reader reads YOUR spines best? Runs each reader on the same labelled crops.

    python -m tools.bakeoff photos_dir/ --readers rapidocr,qwen,paddlevl

Needs the label files from tools.label (titles filled in). Reports, per reader: the share of books whose
title was found in the read text (character error <= 20%), the mean character error, and seconds per
spine. Readers that need a GPU simply fail to load on a CPU machine and are reported as such.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from app.config import Settings
from app.geometry import warp_spine
from app.matcher import normalize
from app.reader import make_reader
from tools.evaluate import load_dir, prepare


def title_error(title: str, read_text: str) -> float:
    """Character error of the title against its best-aligned stretch of the read text (0 = perfect)."""
    want, read = normalize(title), normalize(read_text)
    if not want:
        return 1.0
    if not read:
        return 1.0
    al = fuzz.partial_ratio_alignment(want, read)
    window = read[al.dest_start:al.dest_end] if al else ""
    return min(Levenshtein.distance(want, window), len(want)) / len(want)


def run(items, name: str, cfg: Settings) -> dict:
    try:
        reader = make_reader(name, cfg.min_ocr_conf, cfg.qwen_model, cfg.qwen_batch, cfg.qwen_max_side)
    except Exception as e:  # noqa: BLE001
        return {"reader": name, "error": f"could not load: {e}"}
    errors, t0, n = [], time.time(), 0
    for _photo, _shelf, image, books in items:
        image, books = prepare(image, books, cfg.max_side_px)
        for b in books:
            if "polygon" not in b:
                continue  # anchor-only labels (Library Dataset) have no spine outline to crop
            res = reader.read(warp_spine(image, b["polygon"], 96, 1800, True))
            errors.append(title_error(b["title"], res.text))
            n += 1
    secs = time.time() - t0
    del reader
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    return {"reader": name, "books": n,
            "title_found": round(sum(e <= 0.2 for e in errors) / max(n, 1), 3),
            "mean_char_error": round(sum(errors) / max(n, 1), 3),
            "seconds_per_spine": round(secs / max(n, 1), 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--readers", default="rapidocr,qwen,paddlevl")
    a = ap.parse_args()
    items = load_dir(a.dir)
    if not items:
        print("no labelled photos: run tools.label and fill in the titles first")
        return 1
    cfg = Settings.from_env()
    print(json.dumps([run(items, r.strip(), cfg) for r in a.readers.split(",")], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
