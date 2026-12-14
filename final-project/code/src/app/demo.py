"""Synthetic shelf generator: a clean, fully labelled test photo and the demo for offline mode.

It is not a stand-in for real photos (real shelves are much harder), but it lets the whole
pipeline run end to end with known ground truth, with no photo and no internet.
"""

from __future__ import annotations

import cv2
import numpy as np

from .catalog import _DEMO

PALETTE = [(46, 64, 120), (34, 90, 60), (150, 60, 50), (60, 60, 60), (30, 110, 160), (140, 100, 40),
           (90, 40, 110), (20, 20, 90), (170, 150, 120), (40, 120, 120)]


def _fit_line(text: str, max_w: int, max_h: int, font: int = cv2.FONT_HERSHEY_DUPLEX) -> tuple[float, int]:
    scale = 2.0
    while scale > 0.3:
        (tw, th), base = cv2.getTextSize(text, font, scale, max(int(scale * 1.6), 1))
        if tw <= max_w and th + base <= max_h:
            break
        scale -= 0.05
    return scale, max(int(scale * 1.6), 1)


def _spine(title: str, author: str, w: int, h: int, color: tuple[int, int, int]) -> np.ndarray:
    """A spine of size (h, w). The text is drawn horizontally and turned so it reads top to bottom."""
    canvas = np.full((w, h, 3), color, np.uint8)  # horizontal: height w, width h
    fg = (245, 245, 245) if sum(color) < 400 else (20, 20, 20)
    lines = [(title, 0.62), (author, 0.28)]
    y = int(w * 0.12)
    for text, frac in lines:
        box_h = int(w * frac)
        scale, thick = _fit_line(text, int(h * 0.86), box_h)
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
        cv2.putText(canvas, text, ((h - tw) // 2, y + th), cv2.FONT_HERSHEY_DUPLEX, scale, fg, thick, cv2.LINE_AA)
        y += box_h + int(w * 0.06)
    return cv2.rotate(canvas, cv2.ROTATE_90_CLOCKWISE)


def make_demo_shelf(rows: int = 2, per_row: int = 8, seed: int = 1, return_boxes: bool = False):
    """Returns (BGR image, titles in reading order), plus true spine polygons if return_boxes."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(_DEMO))[: rows * per_row]
    pad, board, row_h = 40, 26, 460
    width = per_row * 105 + 2 * pad
    img = np.full((rows * (row_h + board) + pad, width, 3), (36, 52, 70), np.uint8)
    titles: list[str] = []
    boxes: list[list[list[float]]] = []
    k = 0
    for r in range(rows):
        base_y = pad // 2 + r * (row_h + board) + row_h  # the board's top edge
        x = pad
        for _ in range(per_row):
            title, author, *_ = _DEMO[int(order[k])]
            w = int(rng.integers(72, 102))
            h = int(rng.integers(380, 440))
            color = PALETTE[int(rng.integers(len(PALETTE)))]
            sp = _spine(title, author, w, h, color)
            img[base_y - h: base_y, x: x + w] = sp
            cv2.line(img, (x + w, base_y - h), (x + w, base_y), (10, 10, 10), 2)
            x += w + 3
            titles.append(title)
            boxes.append([[x - w - 3, base_y - h], [x - 3, base_y - h], [x - 3, base_y], [x - w - 3, base_y]])
            k += 1
        cv2.rectangle(img, (0, base_y), (width, base_y + board), (30, 60, 110), -1)
        cv2.line(img, (0, base_y), (width, base_y), (15, 30, 60), 3)
    return (img, titles, boxes) if return_boxes else (img, titles)
