"""Turn labelled photos upside down, labels included: a test of the reading-direction setting with no new data.

Rotating a photo by 180 degrees flips which way its spines read: the Library Dataset's Catalan and Spanish spines
(bottom to top) then read top to bottom, the English convention. Running the same split normal and flipped, with a
fixed direction and with SHELF_QWEN_ROTATION=auto, shows whether auto copes with both conventions.

    python -m tools.flip_photos LABEL_DIR OUT_DIR [--splits splits.json --split test]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def flip_label(label: dict, image_out: Path, w: int, h: int) -> dict:
    out = dict(label, image=str(image_out), shelf=label.get("shelf", "") + "_flipped")
    books = []
    for b in label.get("books", []):
        b = dict(b)
        if "anchor_norm" in b:
            b["anchor_norm"] = [[[1 - x, 1 - y] for x, y in poly] for poly in b["anchor_norm"]]
        for key in ("polygon", "outline"):
            if key in b and b[key]:
                b[key] = [[w - x, h - y] for x, y in b[key]]
        books.append(b)
    out["books"] = books
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels")
    ap.add_argument("out")
    ap.add_argument("--splits", help="splits.json from tools.split: flip only one split")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    keep = None
    if a.splits:
        sp = json.loads(Path(a.splits).read_text())
        assign = sp.get("assign", sp)
        keep = {k for k, v in assign.items() if v == a.split}
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(Path(a.labels).glob("*.json")):
        label = json.loads(f.read_text())
        if "image" not in label or (keep is not None and label.get("shelf") not in keep):
            continue
        img = cv2.imread(label["image"])
        if img is None:
            continue
        h, w = img.shape[:2]
        dst = out / "images" / Path(label["image"]).name
        cv2.imwrite(str(dst), cv2.rotate(img, cv2.ROTATE_180), [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out / f.name).write_text(json.dumps(flip_label(label, dst.resolve(), w, h), ensure_ascii=False))
        n += 1
    print(f"flipped {n} photos into {out}")


if __name__ == "__main__":
    main()
