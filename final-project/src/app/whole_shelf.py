"""Ablation A6: ask the vision-language model to list every book on the whole photo in one pass.

This is the stand-in for how chat assistants and many apps work. It gives no outlines, so it is compared with the
per-spine pipeline on set-level precision / recall / F1. Each listed book goes through the same catalogue and the
same accept rule as the per-spine system, so the only difference measured is "read each spine" vs "read the shelf".
Needs a GPU; reuses an already-loaded QwenReader so the model is in memory once.
"""

from __future__ import annotations

import json
import re

import cv2
import numpy as np

from .reader import chat_inputs

PROMPT = (
    "This photo shows a bookshelf. List every book whose spine you can read, left to right, top shelf first. "
    'Reply with JSON only: [{"title": "...", "author": "..."}, ...]. Use null for an author you cannot read. '
    "Do not include books you cannot read. Do not guess."
)
MAX_SIDE = 1600  # the whole shelf needs more pixels than one spine


def parse_book_list(reply: str) -> list[tuple[str, str]]:
    """[(title, author)] from the model's answer. Tolerates code fences, trailing prose and a cut-off list."""
    m = re.search(r"\[.*\]", reply, re.S)
    text = m.group(0) if m else reply[reply.find("["):] if "[" in reply else ""
    items: list = []
    if text:
        try:
            items = json.loads(text)
        except json.JSONDecodeError:  # cut off mid-list: keep every complete {...}
            items = []
            for obj in re.findall(r"\{[^{}]*\}", text):
                try:
                    items.append(json.loads(obj))
                except json.JSONDecodeError:
                    continue
    out = []
    bad = {"", "null", "none", "unknown", "unreadable", "n/a"}
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        t = str(it.get("title") or "").strip()
        a = str(it.get("author") or "").strip()
        if t.lower() not in bad:
            out.append((t, "" if a.lower() in bad else a))
    return out


class WholeShelfLister:
    name = "whole-shelf"

    def __init__(self, qwen_reader, max_new_tokens: int = 1536, max_side: int = MAX_SIDE):
        self.r = qwen_reader
        self.max_new_tokens, self.max_side = max_new_tokens, max_side

    def list_books(self, image: np.ndarray) -> tuple[list[tuple[str, str]], str, int]:  # pragma: no cover - GPU
        from PIL import Image

        scale = self.max_side / max(image.shape[:2])
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        msgs = [[{"role": "user", "content": [{"type": "image", "image": Image.fromarray(rgb)},
                                               {"type": "text", "text": PROMPT}]}]]
        proc, model, torch = self.r.processor, self.r.model, self.r._torch
        inputs = chat_inputs(proc, msgs).to(model.device)
        with self.r._lock, torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        reply = proc.batch_decode(new, skip_special_tokens=True)[0]
        return parse_book_list(reply), reply, int(new.shape[1])
