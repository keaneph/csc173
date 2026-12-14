"""Time the speed settings on real photos and check they give the same books.

    python -m tools.speedtest photo1.jpg [photo2.jpg ...] [--batch 24] [--rotation cw-first]

Compares, on the same photos and the same GPU:
  outlining  old: SAM 3 float32 + full-image duplicate removal
             new: SAM 3 float16 + box-limited duplicate removal (identical output by construction)
  reading    old: Qwen batches of 8        new: one batch of --batch
and reports the time of each, the speed-up, and how many outlines and readings agree.
"""

from __future__ import annotations

import argparse
import gc
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.geometry import warp_spine  # noqa: E402
from app.main import decode_image  # noqa: E402
from app.segment.sam3 import (Sam3Segmenter, masks_to_polygons,  # noqa: E402
                              masks_to_polygons_reference)


def poly_iou(a, b, shape) -> float:
    ma, mb = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    cv2.fillPoly(ma, [np.round(np.array(a)).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(np.array(b)).astype(np.int32)], 1)
    inter, union = int((ma & mb).sum()), int((ma | mb).sum())
    return inter / union if union else 0.0


def match_outlines(old, new, shape):
    """Greedy one-to-one match at IoU >= 0.5 -> (matched, mean IoU of matches)."""
    used, ious = set(), []
    for a in old:
        best, bi = 0.0, None
        for j, b in enumerate(new):
            if j not in used:
                v = poly_iou(a, b, shape)
                if v > best:
                    best, bi = v, j
        if bi is not None and best >= 0.5:
            used.add(bi)
            ious.append(best)
    return len(ious), (statistics.mean(ious) if ious else 0.0)


def outline(seg: Sam3Segmenter, image, fp16: bool, fast: bool):
    from PIL import Image
    torch = seg._torch
    seg.fp16 = fp16
    h, w = image.shape[:2]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    state = seg._predict(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
    masks = state["masks"].squeeze(1).cpu().numpy().astype(np.uint8)
    scores = state["scores"].float().cpu().numpy()
    t_model = time.perf_counter() - t0
    polys = (masks_to_polygons if fast else masks_to_polygons_reference)(masks, scores, h, w)
    return polys, t_model, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--batch", type=int, default=24, help="new reading batch size (old is 8)")
    ap.add_argument("--rotation", default=None, help="auto | both | cw-first | ccw-first (default: SHELF_QWEN_ROTATION, else auto)")
    args = ap.parse_args()

    images = [decode_image(Path(p).read_bytes(), 3200) for p in args.photos]
    print(f"{len(images)} photo(s). Loading SAM 3 ...", flush=True)
    seg = Sam3Segmenter()
    outline(seg, images[0], True, True)  # warm-up (first call compiles kernels)
    outline(seg, images[0], False, True)

    rows, new_polys = [], []
    for img in images:
        old, om, ot = outline(seg, img, False, False)
        new, nm, nt = outline(seg, img, True, True)
        same, miou = match_outlines(old, new, img.shape[:2])
        rows.append((len(old), len(new), same, miou, om, ot, nm, nt))
        new_polys.append(new)
        print(f"  outlines: old {len(old)} in {ot:.2f}s (model {om:.2f}s) | new {len(new)} in {nt:.2f}s "
              f"(model {nm:.2f}s) | matched {same}, mean IoU {miou:.3f}", flush=True)

    gc.collect()
    seg._torch.cuda.empty_cache()
    print("Loading Qwen3-VL (SAM 3 stays loaded, as in the app) ...", flush=True)
    from app.reader import QwenReader
    reader = QwenReader(batch_size=8, rotation=args.rotation)
    crops_all = [[warp_spine(img, p, 96, 1800, True) for p in polys] for img, polys in zip(images, new_polys)]
    reader.read_batch(crops_all[0][:2])  # warm-up

    read_rows = []
    for crops in crops_all:
        res = {}
        for b in (8, args.batch):
            reader._torch.cuda.empty_cache()
            reader.batch_size = b
            reader._torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = reader.read_batch(crops)
            res[b] = (out, time.perf_counter() - t0)
        a, b = res[8][0], res[args.batch][0]
        same = sum(x.text == y.text for x, y in zip(a, b))
        read_rows.append((len(crops), res[8][1], res[args.batch][1], same))
        print(f"  reading {len(crops)} spines: batch 8 {res[8][1]:.2f}s | batch {args.batch} "
              f"{res[args.batch][1]:.2f}s | identical text {same}/{len(crops)}", flush=True)
        for x, y in zip(a, b):
            if x.text != y.text:
                print(f"     differs: {x.text!r}  vs  {y.text!r}")

    seg_old = sum(r[5] for r in rows); seg_new = sum(r[7] for r in rows)
    rd_old = sum(r[1] for r in read_rows); rd_new = sum(r[2] for r in read_rows)
    n_sp = sum(r[0] for r in read_rows)
    print("\n================ summary ================")
    print(f"photos {len(images)}, spines read {n_sp}, reader rotation {reader.rotation}")
    print(f"outlining : {seg_old:6.2f}s -> {seg_new:6.2f}s  ({seg_old / max(seg_new, 1e-9):.1f}x)")
    print(f"reading   : {rd_old:6.2f}s -> {rd_new:6.2f}s  ({rd_old / max(rd_new, 1e-9):.1f}x)")
    print(f"total     : {seg_old + rd_old:6.2f}s -> {seg_new + rd_new:6.2f}s  "
          f"({(seg_old + rd_old) / max(seg_new + rd_new, 1e-9):.1f}x)")
    print(f"outlines matched (IoU>=0.5): {sum(r[2] for r in rows)}/{sum(r[0] for r in rows)}, "
          f"mean IoU {statistics.mean(r[3] for r in rows):.3f}")
    print(f"identical readings: {sum(r[3] for r in read_rows)}/{n_sp}")
    print(f"GPU memory peak: {seg._torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    del reader, seg
    gc.collect()


if __name__ == "__main__":
    main()
