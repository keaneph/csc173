"""SAM 3 segmenter: one text prompt ("book spine") returns an instance mask per spine.

Written against the sam3 0.1.4 wheel (build_sam3_image_model + Sam3Processor). It needs a CUDA
GPU, PyTorch 2.7+, and access to the gated checkpoint on Hugging Face (see README). It could not
be run in the build environment (no GPU, no Hugging Face access), so it is untested end to end.
"""

from __future__ import annotations

import gzip
import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from ..geometry import Polygon

PROMPT = "book spine"
MIN_AREA_FRAC = 0.0004  # drop specks smaller than this fraction of the photo
NMS_IOU = 0.7  # two masks overlapping more than this are the same spine


BPE_NAME = "bpe_simple_vocab_16e6.txt.gz"
BPE_URLS = (
    "https://github.com/facebookresearch/sam3/raw/main/assets/" + BPE_NAME,
    "https://github.com/openai/CLIP/raw/main/clip/" + BPE_NAME,  # same tokenizer vocabulary
)


def ensure_bpe(cache_dir: Path | None = None) -> str:
    """The sam3 0.1.4 pip package does not ship its tokenizer vocabulary, so fetch it once."""
    cache_dir = cache_dir or Path.home() / ".cache" / "shelf-scanner"
    dest = cache_dir / BPE_NAME
    if dest.exists():
        return str(dest)
    cache_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in BPE_URLS:
        try:
            urllib.request.urlretrieve(url, dest)
            gzip.open(dest).read(100)  # reject an HTML error page saved under the right name
            return str(dest)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{url}: {e}")
            dest.unlink(missing_ok=True)
    raise RuntimeError("Could not download the SAM 3 tokenizer file:\n" + "\n".join(errors))


class Sam3Segmenter:
    name = "sam3"

    def __init__(self, confidence: float = 0.35, prompt: str = PROMPT, fp16: bool | None = None):
        try:
            import torch
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model
        except ImportError as e:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "The SAM 3 backend needs torch and sam3: pip install -r requirements/sam3.txt "
                "(see README, 'GPU setup'). Or run with SHELF_SEGMENTER=classical."
            ) from e
        if not torch.cuda.is_available():  # pragma: no cover
            raise RuntimeError("SAM 3 needs a CUDA GPU. Use SHELF_SEGMENTER=classical on CPU.")
        self._torch = torch
        self.prompt = prompt
        # SHELF_SAM3_FP16=1 runs the model under float16 autocast: much faster on a T4, masks can differ by a pixel.
        # Off by default so the study's numbers reproduce exactly.
        self.fp16 = (os.environ.get("SHELF_SAM3_FP16", "0") == "1") if fp16 is None else fp16
        model = build_sam3_image_model(bpe_path=ensure_bpe())  # checkpoint comes from Hugging Face (gated)
        self.processor = Sam3Processor(model, confidence_threshold=confidence)

    def _predict(self, pil):  # pragma: no cover - needs GPU
        torch = self._torch
        with torch.inference_mode():
            if self.fp16:
                try:
                    with torch.autocast("cuda", dtype=torch.float16):
                        state = self.processor.set_image(pil)
                        state = self.processor.set_text_prompt(prompt=self.prompt, state=state)
                    return state
                except RuntimeError as e:  # an op without a float16 kernel: fall back for good
                    print(f"SAM 3 float16 failed ({e}); using float32 from now on")
                    self.fp16 = False
            state = self.processor.set_image(pil)
            return self.processor.set_text_prompt(prompt=self.prompt, state=state)

    def segment(self, image: np.ndarray) -> list[Polygon]:  # pragma: no cover - needs GPU
        from PIL import Image

        h, w = image.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        state = self._predict(pil)
        masks = state["masks"].squeeze(1).cpu().numpy().astype(np.uint8)  # (N, H, W)
        scores = state["scores"].float().cpu().numpy()
        return masks_to_polygons(masks, scores, h, w)


def mask_box(m: np.ndarray) -> tuple[int, int, int, int] | None:
    """Tight box (y0, y1, x0, x1), end-exclusive, or None for an empty mask."""
    rows, cols = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
    if not len(rows):
        return None
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def box_iou_masks(a: np.ndarray, ba, b: np.ndarray, bb) -> float:
    """Mask IoU computed only inside the two boxes' union. Same value as the full-image IoU, far fewer pixels;
    boxes that do not touch have IoU 0 without looking at any pixel."""
    if ba[1] <= bb[0] or bb[1] <= ba[0] or ba[3] <= bb[2] or bb[3] <= ba[2]:
        return 0.0
    y0, y1, x0, x1 = min(ba[0], bb[0]), max(ba[1], bb[1]), min(ba[2], bb[2]), max(ba[3], bb[3])
    return _mask_iou(a[y0:y1, x0:x1], b[y0:y1, x0:x1])


def masks_to_polygons(masks: np.ndarray, scores: np.ndarray, h: int, w: int) -> list[Polygon]:
    """Drop specks, suppress duplicates (mask IoU > NMS_IOU, highest score wins) and simplify to polygons."""
    order = np.argsort(-scores)
    kept: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
    polys: list[Polygon] = []
    min_area = MIN_AREA_FRAC * h * w
    for i in order:
        m = masks[i]
        box = mask_box(m)
        if box is None:
            continue
        sub = m[box[0]:box[1], box[2]:box[3]]
        if sub.sum() < min_area:
            continue
        if any(box_iou_masks(m, box, k, kb) > NMS_IOU for k, kb in kept):
            continue
        contours, _ = cv2.findContours(np.ascontiguousarray(sub), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        c = max(contours, key=cv2.contourArea)
        eps = 0.01 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        kept.append((m, box))
        polys.append([[float(x + box[2]), float(y + box[0])] for x, y in approx])
    return polys


def masks_to_polygons_reference(masks: np.ndarray, scores: np.ndarray, h: int, w: int) -> list[Polygon]:
    """The original full-image version, kept to check that the fast one gives identical polygons."""
    order = np.argsort(-scores)
    kept: list[np.ndarray] = []
    polys: list[Polygon] = []
    for i in order:
        m = masks[i]
        if m.sum() < MIN_AREA_FRAC * h * w:
            continue
        if any(_mask_iou(m, k) > NMS_IOU for k in kept):
            continue
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        c = max(contours, key=cv2.contourArea)
        eps = 0.01 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        kept.append(m)
        polys.append([[float(x), float(y)] for x, y in approx])
    return polys


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return inter / union if union else 0.0
