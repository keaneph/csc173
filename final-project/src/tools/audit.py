"""Check by hand what the system named on outlines that match no labelled book.

On the Library Dataset the labels cover only what the authors' own pipeline detected, so an accepted answer on an
unlabelled outline may be a real book read correctly, or a real error (a shelf sign named as a book). A seeded random
sample is shown to a person, who marks each one; the share of real errors, with a 95% interval, is then reported.

  python -m tools.audit sample runs/test_o0.jsonl --n 100 --out runs/audit       # crops + sheet + audit.csv
  (open runs/audit/sheet_*.jpg, fill the verdict column of audit.csv: y = that is the named book,
   n = wrong book or not a book, ? = cannot tell)
  python -m tools.audit score runs/audit/audit.csv --records runs/test_o0.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from app.geometry import warp_spine


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def sample(a) -> int:
    rows = [json.loads(line) for line in a.records.read_text().splitlines() if line.strip()]
    extra = [r for r in rows if not r["truth"] and r["accepted"] and r.get("polygon") and r.get("image_path")]
    if not extra:
        print("no extra acceptances with outlines in these records (re-run tools.evaluate with this version)",
              file=sys.stderr)
        return 1
    rng = np.random.default_rng(a.seed)
    pick = sorted(rng.choice(len(extra), size=min(a.n, len(extra)), replace=False).tolist())
    a.out.mkdir(parents=True, exist_ok=True)
    tiles, rows_out = [], []
    for k, i in enumerate(pick, 1):
        r = extra[i]
        img = cv2.imread(r["image_path"])
        if img is None:
            continue
        scale = min(1.0, 3200 / max(img.shape[:2]))
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        crop = warp_spine(img, r["polygon"], 96, 1800, True)
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE) if crop.shape[0] > crop.shape[1] else crop
        crop = cv2.resize(crop, (900, max(60, min(160, int(crop.shape[0] * 900 / max(crop.shape[1], 1))))))
        cv2.imwrite(str(a.out / f"{k:03d}.jpg"), crop)
        label = np.full((70, 900, 3), 255, np.uint8)
        cv2.putText(label, f"{k}. named: {(r.get('top1_title') or '')[:60]}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 2)
        cv2.putText(label, f"read: {r['read'][:70]}", (8, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 90, 90), 1)
        tiles.append(np.vstack([label, crop, np.full((12, 900, 3), 200, np.uint8)]))
        rows_out.append({"n": k, "photo": r["photo"], "kind": r.get("spurious_kind", ""), "read": r["read"],
                         "named": r.get("top1_title") or "", "verdict": ""})
    for s in range(0, len(tiles), 10):  # 10 crops per sheet
        cv2.imwrite(str(a.out / f"sheet_{s // 10 + 1:02d}.jpg"), np.vstack(tiles[s:s + 10]))
    with (a.out / "audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["n", "photo", "kind", "read", "named", "verdict"])
        w.writeheader()
        w.writerows(rows_out)
    print(json.dumps({"extra_acceptances": len(extra), "sampled": len(rows_out), "out": str(a.out)}, indent=1))
    return 0


def score(a) -> int:
    with a.csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    v = [r["verdict"].strip().lower()[:1] for r in rows]
    yes, no = v.count("y"), v.count("n")
    judged = yes + no
    if judged == 0:
        print("fill the verdict column first (y / n / ?)", file=sys.stderr)
        return 1
    lo, hi = wilson(no, judged)
    out = {"judged": judged, "real_book": yes, "real_error": no, "cannot_tell": v.count("?"),
           "error_share": round(no / judged, 4), "error_share_ci95": [round(lo, 4), round(hi, 4)]}
    if a.records:
        recs = [json.loads(line) for line in a.records.read_text().splitlines() if line.strip()]
        acc_l = sum(r["accepted"] for r in recs if r["truth"])
        wrong_l = sum(r["accepted"] and not r["correct"] for r in recs if r["truth"])
        extra = sum(r["accepted"] for r in recs if not r["truth"])
        est = (wrong_l + extra * no / judged) / max(acc_l + extra, 1)
        out.update(accepted_labelled=acc_l, wrong_labelled=wrong_l, extra_accepted=extra,
                   estimated_selective_risk_all=round(est, 4),
                   estimated_selective_risk_all_ci95=[round((wrong_l + extra * lo) / max(acc_l + extra, 1), 4),
                                                      round((wrong_l + extra * hi) / max(acc_l + extra, 1), 4)])
    print(json.dumps(out, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("records", type=Path)
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("score")
    c.add_argument("csv", type=Path)
    c.add_argument("--records", type=Path, default=None)
    a = ap.parse_args()
    return sample(a) if a.cmd == "sample" else score(a)


if __name__ == "__main__":
    sys.exit(main())
