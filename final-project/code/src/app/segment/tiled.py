"""Run a segmenter on overlapping column tiles and merge, so thin spines in big photos are seen larger.

SAM 3 resizes its input to about 1000 px, so a 4000 px wide photo of a long shelf shrinks 4x and
thin spines blur away. Splitting the photo into tiles gives the model more pixels per spine.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..geometry import Polygon

OVERLAP = 0.18


class TiledSegmenter:
    def __init__(self, inner, tiles: int = 2):
        self.inner, self.n = inner, max(1, tiles)
        self.name = inner.name if self.n == 1 else f"{inner.name}x{self.n}"

    def segment(self, image: np.ndarray) -> list[Polygon]:
        """Split into n overlapping COLUMNS of full height. Shelves are wide, and SAM squashes its
        input to a square, so column tiles buy extra horizontal resolution where thin spines need it.
        The overlap is wider than a spine, so every spine lies whole inside at least one tile."""
        if self.n == 1:
            return self.inner.segment(image)
        h, w = image.shape[:2]
        tile_w = w / (self.n - (self.n - 1) * OVERLAP)
        out: list[Polygon] = []
        for c in range(self.n):
            x0 = int(round(c * tile_w * (1 - OVERLAP)))
            x1 = min(int(round(x0 + tile_w)), w)
            for poly in self.inner.segment(image[:, x0:x1]):
                out.append([[x + x0, y] for x, y in poly])
        return merge_duplicates(out)


def _bbox(p: Polygon) -> tuple[float, float, float, float]:
    a = np.asarray(p)
    return a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()


def _overlap(a: Polygon, b: Polygon) -> tuple[float, float, float]:
    """(intersection, area_a, area_b) in pixels, rasterised inside the shared bounding box."""
    ba, bb = _bbox(a), _bbox(b)
    x0, y0 = int(min(ba[0], bb[0])), int(min(ba[1], bb[1]))
    x1, y1 = int(max(ba[2], bb[2])) + 1, int(max(ba[3], bb[3])) + 1
    ma = np.zeros((y1 - y0, x1 - x0), np.uint8)
    mb = np.zeros_like(ma)
    cv2.fillPoly(ma, [np.round(np.asarray(a) - [x0, y0]).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(np.asarray(b) - [x0, y0]).astype(np.int32)], 1)
    return float(np.logical_and(ma, mb).sum()), float(ma.sum()), float(mb.sum())


def merge_duplicates(polys: list[Polygon], iou_thr: float = 0.5, contain_thr: float = 0.8) -> list[Polygon]:
    """Drop the same spine found in two tiles, or a fragment of a spine another tile saw whole.
    The larger outline wins."""
    order = sorted(range(len(polys)), key=lambda i: -cv2.contourArea(np.asarray(polys[i], np.float32)))
    kept: list[Polygon] = []
    for i in order:
        p, bp = polys[i], _bbox(polys[i])
        dup = False
        for k in kept:
            bk = _bbox(k)
            if bp[2] < bk[0] or bk[2] < bp[0] or bp[3] < bk[1] or bk[3] < bp[1]:
                continue
            inter, area_p, area_k = _overlap(p, k)
            if area_p and area_k and (inter / (area_p + area_k - inter) > iou_thr or inter / min(area_p, area_k) > contain_thr):
                dup = True
                break
        if not dup:
            kept.append(p)
    return kept
