"""The public Library Dataset (Llabres et al., DAS 2024; github.com/llabres/library-dataset) as the main benchmark.

What it provides (checked against the repository, Nov 2026):
  data/annotations/library_books_annotations.csv  one row per object the authors' SAM run found:
      image_name, mask_id, title, author, tag (call number), isbn, not_book, not_in_db,
      segmentation_merged_books, series, section, ocr (Amazon Rekognition text read inside that object)
  data/annotations/extra_annotations/raw_ocr_line.npy  per split image: every OCR text line with its polygon
  data/target_lists/library_books.csv  the library's 15,229-book inventory (title, author, tag, series, ISBN)
  images (download separately): the "split" images are the ones the annotations name (e.g. 20221128_104830_1.jpg)
The SAM masks themselves are not released. Each labelled book is therefore LOCATED by the OCR lines that belong
to it: a line whose text occurs in exactly one book's `ocr` string on that image is that book's. Those line
polygons (the "anchor") say where the book is; a predicted outline finds the book when it covers most of the
anchor (tools.evaluate, coverage >= 0.5). About 97% of books get an anchor; the rest are listed and left out.
Spines the authors left untitled become "ignore" regions: an outline on one is neither a hit nor an invented book.

  # 1. convert to the label format tools.evaluate reads (one JSON per image, no images copied)
  python -m tools.library_dataset convert library-dataset/ --images /path/to/split_images --out lib_labels/
  # 2. the closed-set catalogue (keys lib:<row>, the same numbering the converter uses)
  python -m tools.build_catalog --csv library-dataset/data/target_lists/library_books.csv --key-prefix lib \
      --out data/library.db
  # 3. evaluate like any labelled set; splits by original photo, or by library section for the shift test
  python -m tools.split lib_labels/ --out lib_labels/splits.json
  python -m tools.split lib_labels/ --key section --out lib_labels/sections.json
  python -m tools.evaluate lib_labels/ --catalog local --catalog-db data/library.db --mode O0 --out runs/lib_o0.jsonl

Published reference (their Table 3, detection + matching against the library list): 0.573 to 0.641 "accuracy";
the metric is not fully defined in the paper, so any comparison is approximate. Books are mostly Catalan/Spanish.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from app.matcher import normalize

ANN = Path("data/annotations/library_books_annotations.csv")
OCR_LINES = Path("data/annotations/extra_annotations/raw_ocr_line.npy")
TARGETS = Path("data/target_lists/library_books.csv")


class _NumpyOnly(pickle.Unpickler):
    """The .npy files are pickled object arrays. Unpickling can run code, so only numpy's array classes load."""

    def find_class(self, module, name):
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            from numpy._core.multiarray import _reconstruct
            return _reconstruct
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a data file")


def load_ocr_lines(path: Path) -> dict[str, list[dict]]:
    """{split image name: [{"text", "poly": [[x, y] normalised 0..1, ...]}, ...]} (LINE entries only)."""
    with open(path, "rb") as fh:
        version = np.lib.format.read_magic(fh)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        reader(fh)
        arr = _NumpyOnly(fh, encoding="latin1").load()
    out = {}
    for entry in arr:
        lines = []
        for item in entry.get("raw_ocr", []):
            if item.get("Type") != "LINE":
                continue
            poly = [[p["X"], p["Y"]] for p in item["Geometry"]["Polygon"]]
            lines.append({"text": item.get("DetectedText", "").strip(), "poly": poly})
        out[Path(entry["image_path"]).name] = lines
    return out


def target_index(rows: list[dict]):
    by_isbn, by_title = {}, defaultdict(list)
    for i, r in enumerate(rows):
        isbn = "".join(c for c in (r.get("isbn") or r.get("ISBN") or "") if c.isdigit() or c in "Xx")
        if isbn:
            by_isbn.setdefault(isbn, i)
        by_title[normalize(r.get("title", ""))].append(i)
    return by_isbn, by_title


def resolve_key(row: dict, targets: list[dict], by_isbn, by_title) -> str:
    """Catalogue key lib:<row> for a labelled book, or "none" when the library list does not hold it."""
    if row.get("not_in_db") == "True":
        return "none"
    isbn = "".join(c for c in (row.get("isbn") or "") if c.isdigit() or c in "Xx")
    if isbn and isbn in by_isbn:
        return f"lib:{by_isbn[isbn]}"
    cands = by_title.get(normalize(row.get("title", "")), [])
    if len(cands) > 1:  # same title: prefer the same call-number tag, then the same author surname
        tag = (row.get("tag") or "").strip()
        same_tag = [i for i in cands if (targets[i].get("tag") or "").strip() == tag and tag]
        if same_tag:
            cands = same_tag
        else:
            last = normalize((row.get("author") or "").split(",")[0]).split()[-1:]
            cands = [i for i in cands if normalize((targets[i].get("author") or "").split(",")[0]).split()[-1:] == last] or cands
    return f"lib:{cands[0]}" if cands else "none"


def anchor_lines(books: list[dict], lines: list[dict]) -> list[list]:
    """For each book on one image, the OCR line polygons that belong to it and to no other book."""
    out: list[list] = [[] for _ in books]
    for line in lines:
        t = line["text"]
        if len(t) < 2:
            continue
        hits = [i for i, b in enumerate(books) if t in (b.get("ocr") or "")]
        if len(hits) == 1:
            out[hits[0]].append(line["poly"])
    return out


def convert(root: Path, images: Path, out: Path) -> dict:
    targets = list(csv.DictReader((root / TARGETS).open(newline="", encoding="utf-8", errors="replace")))
    by_isbn, by_title = target_index(targets)
    rows = list(csv.DictReader((root / ANN).open(newline="", encoding="utf-8", errors="replace")))
    ocr = load_ocr_lines(root / OCR_LINES)
    files = {p.name: p for p in images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    per_image: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("not_book") != "True":
            per_image[r["image_name"]].append(r)
    out.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    unlocated = []
    for name, books in sorted(per_image.items()):
        if name not in files:
            stats["images_missing_file"] += 1
            continue
        if name not in ocr:
            stats["images_missing_ocr"] += 1
            continue
        anchors = anchor_lines(books, ocr[name])
        entries = []
        for b, anc in zip(books, anchors):
            if not (b.get("title") or "").strip():
                # the authors could not identify this spine: an ignore region, scored neither way
                stats["unidentified_ignored"] += 1
                if anc:
                    entries.append({"title": "", "ignore": True, "anchor_norm": anc})
                continue
            key = resolve_key(b, targets, by_isbn, by_title)
            stats["books"] += 1
            stats["not_in_catalogue"] += key == "none"
            if not anc:
                unlocated.append({"image": name, "title": b["title"]})
                stats["books_unlocated"] += 1
                continue
            tags = ["merged"] if b.get("segmentation_merged_books") == "True" else []
            entries.append({"title": b["title"].strip(), "author": (b.get("author") or "").strip(), "work": key,
                            "anchor_norm": anc, "legible": True, "tags": tags, "ocr_text": b.get("ocr") or "",
                            "tag": b.get("tag", ""), "mask_id": b.get("mask_id")})
        photo = name.rsplit("_", 1)[0]  # the two halves of one original photo are one shelf
        (out / f"{Path(name).stem}.json").write_text(json.dumps(
            {"image": str(files[name].resolve()), "shelf": photo, "section": books[0].get("section", ""),
             "source": "library-dataset", "books": entries}, ensure_ascii=False))
        stats["images"] += 1
    (out / "unlocated.json").write_text(json.dumps(unlocated, ensure_ascii=False, indent=0))
    return dict(stats)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("root", type=Path, help="the cloned library-dataset folder")
    c.add_argument("--images", type=Path, required=True, help="folder holding the unzipped split images")
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    stats = convert(a.root, a.images, a.out)
    print(json.dumps(stats, indent=1))
    return 0 if stats.get("images") else 1


if __name__ == "__main__":
    sys.exit(main())
