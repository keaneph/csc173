"""Spine readers. A reader turns one straightened spine crop into text: `read(crop) -> OcrResult`.

  rapidocr  RapidOCR (PP-OCRv6 small), fast and CPU-friendly. Reads characters only.
  paddlevl  PaddleOCR-VL 1.6, a document-parsing model (0.9B). Transcribes the text it sees.
  qwen      Qwen3-VL, a free open vision-language model. Looks at the spine and answers
            "title and author", so it can name a book even when some letters are unclear.
            Needs a GPU (Colab's free T4 is enough).

Pick with SHELF_READER. Both return the same OcrResult, so nothing downstream changes.
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import os
import re
import threading

import cv2
import numpy as np

from .ocr import OcrResult, SpineReader

log = logging.getLogger(__name__)

PROMPT = (
    "This is a photo of one book spine. Reply with JSON only: "
    '{"title": "...", "author": "..."}. '
    "Write the title and author exactly as printed or, if you recognise the book, as published. "
    "Use null for anything you cannot read. Do not guess."
)
MAX_SIDE = 640  # longest side of the crop sent to the model, in pixels (fewer pixels = fewer visual tokens = faster)


def parse_reply(reply: str) -> tuple[str, str]:
    """Pull (title, author) out of the model's answer. Tolerates code fences and stray prose."""
    m = re.search(r"\{.*?\}", reply, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            title, author = (data.get("title") or ""), (data.get("author") or "")
            clean = lambda v: "" if str(v).strip().lower() in {"null", "none", "unknown", "unreadable", "n/a"} else str(v).strip()  # noqa: E731
            return clean(title), clean(author)
        except (json.JSONDecodeError, AttributeError):
            pass
    t = re.search(r"title\W+(.+)", reply, re.I)
    a = re.search(r"author\W+(.+)", reply, re.I)
    return (t.group(1).strip() if t else ""), (a.group(1).strip() if a else "")


ROTATIONS = {"ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "cw": cv2.ROTATE_90_CLOCKWISE}


def mean_logprobs(new_ids: np.ndarray, logprobs: np.ndarray, pad_id: int | None) -> list[float]:
    """Mean log-probability of each generated answer, padding excluded: how sure the model was of its own words."""
    out = []
    for ids, lps in zip(np.asarray(new_ids), np.asarray(logprobs, float)):
        keep = ids != pad_id if pad_id is not None else np.ones(len(ids), bool)
        vals = lps[keep][np.isfinite(lps[keep])]
        out.append(float(vals.mean()) if len(vals) else -math.inf)
    return out


def choose_reading(cands: list[tuple[str, str, float]]) -> tuple[str, str, str, float] | None:
    """Among (rotation, reply, mean log-prob) answers for one spine, keep the most confident one that names a
    title. European (e.g. Catalan, Spanish) spines read bottom-to-top and English ones top-to-bottom, so the wrong
    rotation shows the model upside-down text; it still answers, but with lower confidence."""
    best = None
    for rot, reply, lp in cands:
        title, author = parse_reply(reply)
        if title and (best is None or lp > best[3]):
            best = (rot, title, author, lp)
    return best


def reading_confidence(mean_lp: float, has_author: bool) -> float:
    """Reader confidence in 0..1: the geometric-mean token probability, a little lower without an author."""
    if not math.isfinite(mean_lp):
        return 0.0
    return max(0.0, min(1.0, math.exp(mean_lp) * (1.0 if has_author else 0.85)))


ROTATION_MODES = ("auto", "both", "cw-first", "ccw-first")
AUTO_PROBE = 6  # spines per shelf read both ways to choose the direction in "auto" mode


def _rotation_mode(rotation: str | None) -> str:
    mode = (rotation or os.environ.get("SHELF_QWEN_ROTATION") or "auto").lower()
    if mode not in ROTATION_MODES:
        raise ValueError("SHELF_QWEN_ROTATION must be one of: " + ", ".join(ROTATION_MODES))
    return mode


def probe_indices(n: int, k: int = AUTO_PROBE) -> list[int]:
    """k spines spread evenly along the shelf (all of them if there are k or fewer)."""
    if n <= k:
        return list(range(n))
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def pick_direction(cands: list[list[tuple[str, str, float]]], idx: list[int]) -> str:
    """The direction in which more probe spines give a title; ties go to the higher mean log-probability."""
    score = {}
    for rot in ("cw", "ccw"):
        got = [choose_reading([c for c in cands[i] if c[0] == rot]) for i in idx]
        lps = [g[3] for g in got if g is not None]
        score[rot] = (len(lps), sum(lps) / len(lps) if lps else float("-inf"))
    return "cw" if score["cw"] >= score["ccw"] else "ccw"


def plan_reading(mode: str, n: int):
    """The passes a read makes: [(rotation or None, spine indices or None)]. A None rotation means "the direction
    chosen from the probe"; None indices mean "only spines that have no title yet"."""
    every = list(range(n))
    if mode == "both":
        return [("ccw", every), ("cw", every)]
    if mode == "auto":
        probe = probe_indices(n)
        rest = [i for i in every if i not in set(probe)]
        return [("cw", probe), ("ccw", probe), (None, rest), ("other", None)]
    first = "cw" if mode == "cw-first" else "ccw"
    return [(first, every), ("ccw" if first == "cw" else "cw", None)]


def chat_inputs(processor, messages):
    """Tokenise chat messages with images, padded to one batch. Newer transformers take padding inside
    processor_kwargs (and warn on a bare padding=True); older ones only know the bare keyword."""
    kw = dict(tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    if "processor_kwargs" in inspect.signature(processor.apply_chat_template).parameters:
        return processor.apply_chat_template(messages, processor_kwargs={"padding": True}, **kw)
    return processor.apply_chat_template(messages, padding=True, **kw)


def _result(c: list[tuple[str, str, float]], n_tokens: int) -> OcrResult:
    raw = " | ".join(f"[{r} {lp:.2f}] {t}" for r, t, lp in c)
    best = choose_reading(c)
    if best is None:
        return OcrResult("", 0.0, c[0][0] if c else "ccw", raw, n_tokens)
    rot, title, author, lp = best
    return OcrResult(f"{title} {author}".strip(), reading_confidence(lp, bool(author)), rot, raw, n_tokens)


def _last_pass_for(plan, k: int, mode: str) -> str:
    """When pass k makes a spine's reading final: "always" (no later pass will read it), "if-title" (only a spine
    still without a title is retried later), or "never" (a later pass reads it anyway)."""
    if mode == "both":
        return "always" if k == 1 else "never"
    if mode == "auto":
        return {0: "never", 1: "always", 2: "if-title"}.get(k, "always")
    return "if-title" if k == 0 else "always"


class _RowWatcher:
    """A stopping criterion that never stops anything: after each generation step it reports every answer in the
    batch that has just ended (its end-of-sequence token), with the same text, token count and mean log-probability
    the finished batch will give it. transformers calls it as (input_ids, scores), where scores is the tuple of
    every step's scores so far when output_scores=True (which _generate always sets)."""

    def __init__(self, reader, start: int, on_row, pad):
        import torch
        self.r, self.start, self.on_row, self.pad, self.torch = reader, start, on_row, pad, torch
        eos = reader.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) - {None}
        self.done: set[int] = set()
        self.broken = False

    def __call__(self, input_ids, scores, **kwargs):
        torch = self.torch
        if not self.broken:
            try:
                self._report_finished(input_ids, scores)
            except Exception:  # noqa: BLE001 - live progress is a nicety: never let it stop the reading
                log.exception("live progress hook failed; this batch will be reported when it finishes")
                self.broken = True
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

    def _report_finished(self, input_ids, scores) -> None:
        torch = self.torch
        steps = scores if isinstance(scores, (tuple, list)) else (scores,)
        tok = input_ids[:, -1]
        for j in range(input_ids.shape[0]):
            if j in self.done or int(tok[j]) not in self.eos:
                continue
            self.done.add(j)
            ids = input_ids[j, self.start:]
            n = min(len(steps), ids.shape[0])  # one score per generated token
            lp = torch.stack([torch.log_softmax(steps[-n + t][j], dim=-1)[ids[-n + t]] for t in range(n)])
            ids_np = ids.cpu().numpy()
            text = self.r.processor.decode(ids_np, skip_special_tokens=True)
            mean = mean_logprobs(ids_np[None], lp.float().cpu().numpy()[None], self.pad)[0]
            self.on_row(j, text, int((ids_np != self.pad).sum()), mean)


class QwenReader:
    """rotation (SHELF_QWEN_ROTATION), i.e. which way a vertical spine is turned before it is read:
      "auto" (default): read a few spines of the shelf both ways, keep the direction that reads better for the rest,
                 and retry the other direction only for spines that still have no title. Handles English
                 (top-to-bottom) and Catalan/Spanish (bottom-to-top) shelves without a setting.
      "cw-first" / "ccw-first": one fixed direction, the other only on an empty answer (the study used cw-first).
      "both": every spine both ways, keep the more confident answer (about 2x the reading time)."""
    name = "qwen"

    def __init__(self, model_id: str = "Qwen/Qwen3-VL-4B-Instruct", batch_size: int = 8, max_side: int = MAX_SIDE,
                 max_new_tokens: int = 48, rotation: str | None = None):
        self.rotation = _rotation_mode(rotation)
        try:
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as e:  # pragma: no cover - environment dependent
            raise RuntimeError("The qwen reader needs: pip install -U transformers accelerate torch") from e
        self._torch = torch
        self.batch_size, self.max_side, self.max_new_tokens = max(1, batch_size), max_side, max_new_tokens
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # float16: Colab's T4 has no bfloat16. ~9 GB for the 4B model.
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.float16 if device == "cuda" else torch.float32, device_map=device)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = "left"  # required for batched generation
        self._lock = threading.Lock()

    def _prep(self, crop: np.ndarray, code: int) -> np.ndarray:
        scale = self.max_side / max(crop.shape[:2])
        if scale < 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(cv2.rotate(crop, code), cv2.COLOR_BGR2RGB)

    def _ask_batch(self, rgbs: list[np.ndarray], on_row=None) -> list[tuple[str, int, float]]:
        """One generate() call for several spines -> (reply, tokens, mean log-prob). On CUDA out-of-memory, halves.
        The retry happens after the except block, so the failed attempt's tensors are freed first.
        on_row(j, reply, tokens, mean_lp) is called the moment answer j finishes, while the others still run."""
        try:
            return self._generate(rgbs, on_row)
        except self._torch.cuda.OutOfMemoryError:
            if len(rgbs) == 1:
                raise
        self._torch.cuda.empty_cache()
        mid = len(rgbs) // 2
        second = None if on_row is None else (lambda j, *a: on_row(j + mid, *a))
        return self._ask_batch(rgbs[:mid], on_row) + self._ask_batch(rgbs[mid:], second)

    def _generate(self, rgbs: list[np.ndarray], on_row=None) -> list[tuple[str, int, float]]:
        from PIL import Image

        torch = self._torch
        messages = [[{"role": "user", "content": [{"type": "image", "image": Image.fromarray(r)},
                                                   {"type": "text", "text": PROMPT}]}] for r in rgbs]
        inputs = chat_inputs(self.processor, messages).to(self.model.device)
        pad = self.processor.tokenizer.pad_token_id
        extra = {}
        if on_row is not None:
            extra["stopping_criteria"] = [_RowWatcher(self, inputs["input_ids"].shape[1], on_row, pad)]
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      output_scores=True, return_dict_in_generate=True, **extra)
            new = out.sequences[:, inputs["input_ids"].shape[1]:]
            # Log-probability of each chosen token, one step at a time: the same numbers as
            # compute_transition_scores(normalize_logits=True) without stacking every step's full vocabulary.
            lps = torch.stack([torch.log_softmax(step, dim=-1).gather(1, new[:, i:i + 1]).squeeze(1)
                               for i, step in enumerate(out.scores)], dim=1)
        texts = self.processor.batch_decode(new, skip_special_tokens=True)
        means = mean_logprobs(new.cpu().numpy(), lps.float().cpu().numpy(), pad)
        del out, inputs, lps
        return [(t, int((row != pad).sum()), m) for t, row, m in zip(texts, new, means)]

    def _pass(self, crops, idx, rotation, on_row=None):
        answers = []
        for start in range(0, len(idx), self.batch_size):
            chunk = idx[start:start + self.batch_size]
            cb = None if on_row is None else (lambda j, *a, chunk=chunk: on_row(chunk[j], *a))
            with self._lock:
                answers += self._ask_batch([self._prep(crops[i], ROTATIONS[rotation]) for i in chunk], cb)
        return answers

    def read_batch(self, crops: list[np.ndarray], on_result=None, on_pass=None) -> list[OcrResult]:
        """Read every crop. Optional live hooks, called from this (worker) thread:
        on_pass(indices, rotation) when a pass over some spines starts, and on_result(i, OcrResult) the moment
        spine i's reading is final (its answer named a title, or no further pass will try it). Each spine is
        reported exactly once, with the same result the returned list holds."""
        cands: list[list[tuple[str, str, float]]] = [[] for _ in crops]
        tokens = [0] * len(crops)
        probe: list[int] = []
        chosen = None
        reported: set[int] = set()
        plan = plan_reading(self.rotation, len(crops))

        def report(i: int, extra=None) -> None:
            if on_result is not None and i not in reported:
                reported.add(i)
                c = cands[i] + ([extra[0]] if extra else [])
                on_result(i, _result(c, tokens[i] + (extra[1] if extra else 0)))

        for k, (rotation, idx) in enumerate(plan):
            if self.rotation == "auto" and rotation is None:  # the probe is done: pick the shelf's direction
                chosen = pick_direction(cands, probe)
                rotation = chosen
            elif rotation == "other":
                rotation = "ccw" if chosen == "cw" else "cw"
            if idx is None:  # second try only for spines with no title yet (probe spines were already read both ways)
                idx = [i for i in range(len(crops)) if i not in set(probe) and choose_reading(cands[i]) is None]
            if self.rotation == "auto" and not chosen:
                probe = sorted(set(probe) | set(idx))
            if not idx:
                continue
            last = _last_pass_for(plan, k, self.rotation)

            def on_row(i, reply, n, lp, rotation=rotation, last=last):
                answer = (rotation, reply.strip(), lp)
                if last == "always" or (last == "if-title" and choose_reading(cands[i] + [answer]) is not None):
                    report(i, (answer, n))

            if on_pass is not None:
                on_pass(list(idx), rotation)
            for i, (reply, n, lp) in zip(idx, self._pass(crops, idx, rotation, on_row if on_result else None)):
                cands[i].append((rotation, reply.strip(), lp))
                tokens[i] += n
                if last == "always" or (last == "if-title" and choose_reading(cands[i]) is not None):
                    report(i)  # rows that ran to the token limit, or a reader without live rows
        self.last_direction = chosen
        out = [_result(c, tokens[i]) for i, c in enumerate(cands)]
        for i in range(len(crops)):
            report(i)
        return out

    def read(self, crop: np.ndarray) -> OcrResult:
        return self.read_batch([crop])[0]


def markdown_to_text(md: str) -> str:
    """Flatten the Markdown PaddleOCR-VL writes into plain words (drops images, tags, symbols)."""
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", md)  # images
    md = re.sub(r"<[^>]+>", " ", md)  # html fragments
    md = re.sub(r"[#*_`>|\-]{1,}", " ", md)  # markdown punctuation
    return re.sub(r"\s+", " ", md).strip()


class PaddleVLReader:
    """PaddleOCR-VL 1.6 through the `paddleocr` package (usage as given in its documentation):
         pipeline = PaddleOCRVL(pipeline_version="v1.6"); pipeline.predict(path); res.save_to_markdown(dir)
    Install: paddlepaddle (GPU build on Colab) and `pip install "paddleocr[doc-parser]"`.
    It is a page parser, so on a single spine it may find no 'layout' and return nothing: that is
    exactly what the bake-off is for.
    """

    name = "paddlevl"

    def __init__(self) -> None:
        try:
            from paddleocr import PaddleOCRVL
        except ImportError as e:  # pragma: no cover - environment dependent
            raise RuntimeError('The paddlevl reader needs paddlepaddle and: pip install "paddleocr[doc-parser]"') from e
        self.pipeline = PaddleOCRVL(pipeline_version="v1.6")
        self._lock = threading.Lock()

    def _transcribe(self, img: np.ndarray) -> str:  # pragma: no cover - needs paddle
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spine.png"
            cv2.imwrite(str(path), img)
            with self._lock:
                for res in self.pipeline.predict(str(path)):
                    res.save_to_markdown(save_path=tmp)
            return markdown_to_text(" ".join(p.read_text(errors="ignore") for p in sorted(Path(tmp).rglob("*.md"))))

    def read(self, crop: np.ndarray) -> OcrResult:  # pragma: no cover - needs paddle
        for rotation, code in (("ccw", cv2.ROTATE_90_COUNTERCLOCKWISE), ("cw", cv2.ROTATE_90_CLOCKWISE)):
            text = self._transcribe(cv2.rotate(crop, code))
            if text:
                return OcrResult(text, 0.8, rotation)
        return OcrResult("", 0.0, "ccw")


def make_reader(kind: str, min_conf: float = 0.35, qwen_model: str = "Qwen/Qwen3-VL-4B-Instruct",
                qwen_batch: int = 8, qwen_max_side: int = MAX_SIDE):
    if kind == "rapidocr":
        return SpineReader(min_conf)
    if kind == "qwen":
        return QwenReader(qwen_model, qwen_batch, qwen_max_side)
    if kind == "paddlevl":
        return PaddleVLReader()
    raise ValueError(f"unknown reader {kind!r}; use 'rapidocr', 'qwen' or 'paddlevl'")
