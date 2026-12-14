"""CPU-only fallback segmenter for upright books on a level shelf.

It looks for the long vertical edges between neighbouring spines and cuts the shelf there.
It needs no weights and runs in milliseconds, so the app works anywhere and doubles as the
evaluation baseline. It is NOT a substitute for SAM 3 on leaning, stacked or cluttered shelves.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..geometry import Polygon

ANALYSIS_WIDTH = 1600
PEAK_STD = 0.5  # column-cut threshold: profile mean + this many standard deviations
MIN_GAP = 0.02  # closest two cuts may be, as a fraction of the band height


def _local_maxima(profile: np.ndarray, threshold: float, min_dist: int) -> list[int]:
    """Indices of peaks above threshold, strongest first, at least min_dist apart."""
    cand = [i for i in range(1, len(profile) - 1)
            if profile[i] >= threshold and profile[i] >= profile[i - 1] and profile[i] > profile[i + 1]]
    cand.sort(key=lambda i: -profile[i])
    kept: list[int] = []
    for i in cand:
        if all(abs(i - j) >= min_dist for j in kept):
            kept.append(i)
    return sorted(kept)


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    k = max(k | 1, 3)
    return np.convolve(x, np.ones(k) / k, mode="same")


class ClassicalSegmenter:
    name = "classical"

    def segment(self, image: np.ndarray) -> list[Polygon]:
        h0, w0 = image.shape[:2]
        scale = min(1.0, ANALYSIS_WIDTH / w0)
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        h, w = gray.shape

        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        strong = lambda g: (g > max(float(g.mean() + 0.5 * g.std()), 1.0)).astype(np.uint8)  # noqa: E731

        ex, ey = strong(gx), strong(gy)
        bands = self._bands(ey, ex, h, w)
        polys: list[Polygon] = []
        inv = 1.0 / scale
        busy = np.maximum(ex, ey)
        for top, bottom in bands:
            cols = self._columns(ex[top:bottom], bottom - top)
            # drop empty stretches (wall, shelf end): a spine has print and edges, a gap has none
            density = [float(busy[top:bottom, int(a):int(b) + 1].mean()) for a, b in cols]
            if density:
                floor = 0.3 * float(np.median(density))
                cols = [c for c, d in zip(cols, density) if d >= floor]
            for left, right in cols:
                inset = 0.02 * (bottom - top)
                y0, y1 = top + inset, bottom - inset
                polys.append([[left * inv, y0 * inv], [right * inv, y0 * inv],
                              [right * inv, y1 * inv], [left * inv, y1 * inv]])
        return polys

    @staticmethod
    def _bands(edges_y: np.ndarray, edges_x: np.ndarray, h: int, w: int) -> list[tuple[int, int]]:
        """Shelf rows as (top, bottom) pixel ranges, found from long horizontal lines (the boards)."""
        # close small gaps first: a board edge breaks wherever a spine happens to match its colour
        close = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 25, 5), 1))
        edges_y = cv2.morphologyEx(edges_y, cv2.MORPH_CLOSE, close)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(int(w * 0.6), 15), 1))
        lines = cv2.morphologyEx(edges_y, cv2.MORPH_OPEN, kernel)
        profile = _smooth(lines.sum(axis=1).astype(np.float32), max(h // 100, 3))
        if profile.max() <= 0:
            return [(0, h)]
        boards = _local_maxima(profile, 0.4 * float(profile.max()), max(h // 8, 10))
        # a real board is a plain bar: just above or just below its edge there are almost no
        # vertical edges, whereas a line of text or a spine top has them on both sides
        vert = edges_x.mean(axis=1)
        typical = float(np.median(vert)) + 1e-6
        win = max(h // 80, 3)

        def plain(y: int, lo: int, hi: int) -> bool:
            seg = vert[max(lo, 0):max(hi, 0)]
            return seg.size > 0 and float(seg.mean()) < 0.25 * typical

        boards = [y for y in boards if plain(y, y + win, y + 3 * win) or plain(y, y - 3 * win, y - win)]
        cuts = [0] + boards + [h]
        bands = [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a >= 0.12 * h]
        return bands or [(0, h)]

    @staticmethod
    def _columns(edges_x: np.ndarray, band_h: int) -> list[tuple[float, float]]:
        """Spine column ranges (left, right) inside one band."""
        w = edges_x.shape[1]
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(int(band_h * 0.35), 5)))
        lines = cv2.morphologyEx(edges_x, cv2.MORPH_OPEN, kernel)
        profile = _smooth(lines.sum(axis=0).astype(np.float32), 3)
        if profile.max() <= 0:
            return []
        threshold = float(profile.mean() + PEAK_STD * profile.std())
        cuts = _local_maxima(profile, threshold, max(int(band_h * MIN_GAP), 6))
        bounds = [0] + cuts + [w - 1]
        lo, hi = 0.03 * band_h, 0.55 * band_h  # plausible spine widths
        return [(float(a), float(b)) for a, b in zip(bounds, bounds[1:]) if lo <= b - a <= hi]
