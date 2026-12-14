"""Read the text on a straightened spine crop.

Spine text runs along the long side, and which way it reads depends on the publisher's country,
so we try both rotations and keep the one that reads better. If the first orientation already
reads confidently we skip the second one, which roughly halves OCR time on typical shelves.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass

import cv2
import numpy as np

CONFIDENT_SCORE = 12.0  # weighted characters; above this the first rotation is accepted as-is
PAD_FRAC = 0.12
DET_MAX_SIDE = 960  # detector input cap in pixels (long side)


@dataclass
class OcrResult:
    text: str
    conf: float  # mean confidence of the kept lines, 0..1
    rotation: str  # "cw" | "ccw" | "none"
    raw: str = ""  # the model's raw answer, for the dev panel (vision-language readers)
    tokens: int = 0  # tokens generated (vision-language readers)


class SpineReader:
    """Wraps one RapidOCR engine (PP-OCRv6 small models bundled in the wheel, ONNX Runtime)."""

    name = "rapidocr"

    def __init__(self, min_conf: float = 0.35):
        from rapidocr import RapidOCR  # imported lazily: keeps tests that mock OCR fast

        # Defaults upscale every image to at least 736 px on its short side, which made a 160 px
        # spine crop take ~2.6 s. Capping the long side instead is ~20x faster with the same text.
        # The angle classifier is off because we already try both rotations ourselves.
        self.engine = RapidOCR(params={"Det.limit_type": "max", "Det.limit_side_len": DET_MAX_SIDE,
                                       "Global.use_cls": False})
        self.min_conf = min_conf
        self._lock = threading.Lock()  # one engine, one caller at a time

    def read(self, crop: np.ndarray) -> OcrResult:
        pad = max(int(min(crop.shape[:2]) * PAD_FRAC), 4)
        crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        h, w = crop.shape[:2]
        if h < 1.4 * w:  # not clearly a tall spine: a book lying flat or a stack, read it as is
            return self._best([("none", crop)])
        # English-language spines read top to bottom, which is upright after a counter-clockwise turn
        first = self._run("ccw", cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE))
        if first[0] >= CONFIDENT_SCORE:
            return first[1]
        second = self._run("cw", cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE))
        return (second if second[0] > first[0] else first)[1]

    def _best(self, items: list[tuple[str, np.ndarray]]) -> OcrResult:
        runs = [self._run(name, img) for name, img in items]
        return max(runs, key=lambda r: r[0])[1]

    def _run(self, rotation: str, img: np.ndarray) -> tuple[float, OcrResult]:
        with self._lock:
            out = self.engine(img)
        if out is None or out.txts is None or len(out.txts) == 0:
            return 0.0, OcrResult("", 0.0, rotation)
        boxes = np.asarray(out.boxes).reshape(len(out.txts), 4, 2)
        lines = []
        for txt, score, box in zip(out.txts, out.scores, boxes):
            txt = clean(txt)
            if txt and float(score) >= self.min_conf:
                lines.append((float(box[:, 1].mean()), float(box[:, 0].min()), txt, float(score)))
        if not lines:
            return 0.0, OcrResult("", 0.0, rotation)
        lines.sort()  # top to bottom, then left to right: title before author on most spines
        text = " ".join(t for _, _, t, _ in lines)
        weighted = sum(len(t) * s for _, _, t, s in lines)
        conf = sum(s for *_, s in lines) / len(lines)
        return weighted, OcrResult(text, conf, rotation)


def clean(text: str) -> str:
    text = text.replace("|", "I")
    text = re.sub(r"\s+", " ", text).strip()
    return text if re.search(r"[A-Za-z0-9]{2}", text) else ""
