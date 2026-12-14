"""Spine segmenters. Each takes a BGR image and returns one polygon per spine."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ..geometry import Polygon


class Segmenter(Protocol):
    name: str

    def segment(self, image: np.ndarray) -> list[Polygon]: ...


def make_segmenter(kind: str, tiles: int = 1) -> Segmenter:
    inner = _make(kind)
    if tiles > 1:
        from .tiled import TiledSegmenter

        return TiledSegmenter(inner, tiles)
    return inner


def _make(kind: str) -> Segmenter:
    if kind == "sam3":
        from .sam3 import Sam3Segmenter  # lazy: needs torch + the gated checkpoint

        return Sam3Segmenter()
    if kind == "classical":
        from .classical import ClassicalSegmenter

        return ClassicalSegmenter()
    raise ValueError(f"unknown segmenter {kind!r}; use 'classical' or 'sam3'")
