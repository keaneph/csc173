import json

import cv2
import numpy as np

from app.demo import make_demo_shelf
from app.geometry import iou
from app.segment.classical import ClassicalSegmenter
from tools.benchmark_coco import load_coco, score


def _naive_iou(a, b, size):
    h, w = size
    ma, mb = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    cv2.fillPoly(ma, [np.round(np.asarray(a)).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(np.asarray(b)).astype(np.int32)], 1)
    u = int(np.logical_or(ma, mb).sum())
    return int(np.logical_and(ma, mb).sum()) / u if u else 0.0


def test_fast_iou_matches_full_canvas_iou():
    rng = np.random.default_rng(3)
    for _ in range(60):
        a = rng.uniform(-30, 130, (4, 2))
        b = a + rng.uniform(-25, 25, (4, 2))
        assert abs(iou(a, b, (100, 100)) - _naive_iou(a, b, (100, 100))) < 1e-9
    assert iou([[0, 0], [10, 0], [10, 10], [0, 10]], [[50, 50], [60, 50], [60, 60], [50, 60]], (100, 100)) == 0.0


def test_benchmark_scores_a_coco_dataset(tmp_path):
    items, images, anns = [], [], []
    for seed in (1, 2):
        img, _, boxes = make_demo_shelf(seed=seed, return_boxes=True)
        name = f"s{seed}.jpg"
        cv2.imwrite(str(tmp_path / name), img)
        images.append({"id": seed, "file_name": name})
        for b in boxes:
            anns.append({"image_id": seed, "segmentation": [np.asarray(b).ravel().tolist()]})
        items.append(seed)
    anns.append({"image_id": 1, "segmentation": {"counts": "x", "size": [1, 1]}})  # run-length mask: skipped
    ann_path = tmp_path / "ann.json"
    ann_path.write_text(json.dumps({"images": images, "annotations": anns}))
    loaded, skipped = load_coco(tmp_path, ann_path, None, 0)
    assert len(loaded) == 2 and skipped == 1
    result = score(loaded, ClassicalSegmenter(), seed=0)
    assert result["photos"] == 2 and result["spines"] == 32 and result["recall@0.5"] >= 0.95
    lo, hi = result["recall_ci95"]
    assert lo <= result["recall@0.5"] <= hi
    limited, _ = load_coco(tmp_path, ann_path, 1, 0)
    assert len(limited) == 1 and limited == load_coco(tmp_path, ann_path, 1, 0)[0]  # seeded: repeatable
