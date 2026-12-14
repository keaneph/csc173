"""Polygon helpers: straighten a spine into an upright crop and group spines into shelf rows."""

from __future__ import annotations

import cv2
import numpy as np

Polygon = list[list[float]]


def poly_area(poly: Polygon) -> float:
    return float(cv2.contourArea(np.asarray(poly, dtype=np.float32)))


def poly_center(poly: Polygon) -> tuple[float, float]:
    p = np.asarray(poly, dtype=np.float32)
    return float(p[:, 0].mean()), float(p[:, 1].mean())


def order_quad(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def min_rect(poly: Polygon) -> np.ndarray:
    """Tightest rotated rectangle around the polygon, as an ordered (4, 2) quad."""
    return order_quad(cv2.boxPoints(cv2.minAreaRect(np.asarray(poly, dtype=np.float32))))


def warp_spine(img: np.ndarray, poly: Polygon, min_short: int = 96, max_long: int = 1800,
               mask_outside: bool = False) -> np.ndarray:
    """Cut the spine out and straighten it so its long side is vertical.

    The result is upscaled when the spine is thin, because OCR needs text at least ~30 px tall.
    """
    quad = min_rect(poly)
    w = float(np.linalg.norm(quad[1] - quad[0]))
    h = float(np.linalg.norm(quad[3] - quad[0]))
    if w > h:  # long side is the first edge: rotate the quad so it ends up vertical
        quad = np.roll(quad, -1, axis=0)
        w, h = h, w
    w, h = max(w, 1.0), max(h, 1.0)
    scale = max(1.0, min_short / w)
    scale = min(scale, max_long / h) if h * scale > max_long else scale
    out_w, out_h = max(int(round(w * scale)), 8), max(int(round(h * scale)), 8)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(quad, dst)
    crop = cv2.warpPerspective(img, m, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if len(poly) > 4 or mask_outside:
        # Leaning books overlap their neighbours' rectangles. Paint everything outside the spine's own
        # outline with the spine's average colour so the neighbours' text is not read as this book's.
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.round(np.asarray(poly)).astype(np.int32)], 255)
        wm = cv2.warpPerspective(mask, m, (out_w, out_h), flags=cv2.INTER_NEAREST, borderValue=0)
        inside = wm > 0
        if inside.sum() > 0.2 * inside.size:
            fill = crop[inside].mean(axis=0)
            crop = crop.copy()
            crop[~inside] = fill.astype(np.uint8)
    return crop


def group_rows(polys: list[Polygon]) -> list[tuple[int, int]]:
    """Assign each polygon (row, order). Rows run top to bottom, order is left to right
    within a row and then continues across rows, so arrow keys read like text.

    A new row starts when a spine's centre is more than half a typical spine height below
    the row's running mean.
    """
    if not polys:
        return []
    centers = np.array([poly_center(p) for p in polys])
    heights = np.array([max(float(np.ptp(np.asarray(p, dtype=np.float32)[:, 1])), 1.0) for p in polys])
    gap = 0.5 * float(np.median(heights))
    by_y = np.argsort(centers[:, 1])
    rows: list[list[int]] = []
    row_mean = 0.0
    for i in by_y:
        if rows and centers[i, 1] - row_mean <= gap:
            rows[-1].append(int(i))
            row_mean = float(np.mean([centers[j, 1] for j in rows[-1]]))
        else:
            rows.append([int(i)])
            row_mean = float(centers[i, 1])
    result = [(0, 0)] * len(polys)
    order = 0
    for r, members in enumerate(rows):
        for i in sorted(members, key=lambda j: centers[j, 0]):
            result[i] = (r, order)
            order += 1
    return result


def iou(a: Polygon, b: Polygon, size: tuple[int, int]) -> float:
    """Mask IoU of two polygons on a canvas of (height, width). Used by the evaluation scripts.

    Rasterises only the box around both polygons, and returns 0 at once when the boxes do not touch, so
    scoring a 4000x3000 photo with 25 spines costs milliseconds instead of seconds. Same result as a full canvas."""
    h, w = size
    pa = np.round(np.asarray(a)).astype(np.int32)
    pb = np.round(np.asarray(b)).astype(np.int32)
    (ax0, ay0), (ax1, ay1) = pa.min(0), pa.max(0)
    (bx0, by0), (bx1, by1) = pb.min(0), pb.max(0)
    if ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0:
        return 0.0
    x0, y0 = max(0, min(ax0, bx0)), max(0, min(ay0, by0))
    x1, y1 = min(w - 1, max(ax1, bx1)), min(h - 1, max(ay1, by1))
    if x1 < x0 or y1 < y0:
        return 0.0
    off = np.array([x0, y0], np.int32)
    ma = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    mb = np.zeros_like(ma)
    cv2.fillPoly(ma, [pa - off], 1)
    cv2.fillPoly(mb, [pb - off], 1)
    inter = int(np.logical_and(ma, mb).sum())
    union = int(np.logical_or(ma, mb).sum())
    return inter / union if union else 0.0
