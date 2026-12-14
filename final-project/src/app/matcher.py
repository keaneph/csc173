"""Turn noisy OCR text plus catalogue candidates into an accept / ask decision.

We never accept a guess silently: the top candidate must score high AND beat the runner-up by a
margin, otherwise the spine is shown as uncertain with the top three to pick from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from .models import Book

_STOP = {"the", "a", "an", "of", "and", "by", "novel", "book", "books", "press", "publishing", "edition"}


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> list[str]:
    return [t for t in normalize(text).split() if t not in _STOP and len(t) > 1]


def _ref_tokens(book: Book) -> list[tuple[str, str]]:
    """Reference tokens as (token, kind): 'T' main title, 'S' subtitle, 'A' author.

    Spines often print the subtitle ("A Wonder Story") and often omit it, so subtitle words may
    explain what is on the spine (precision) but are not required to appear (recall).
    Authors also get their neighbouring names glued together, because OCR often drops the space.
    """
    main, _, sub = book.title.partition(":")
    out = [(t, "T") for t in tokens(main.split("(")[0])] + [(t, "S") for t in tokens(sub)]
    for name in book.authors[:2]:
        parts = tokens(name)
        out += [(t, "A") for t in parts]
        out += [(a + b, "A") for a, b in zip(parts, parts[1:])]
    return out


def _split_glued(ocr: list[str], refs: list[str]) -> list[str]:
    """OCR often runs two words together ('palaciowhite'). Split a token around any known
    reference word it contains."""
    out: list[str] = []
    for tok in ocr:
        parts = [tok]
        for r in refs:
            if len(r) < 4:
                continue
            nxt: list[str] = []
            for p in parts:
                if p != r and len(p) > len(r) and r in p:
                    i = p.index(r)
                    nxt += [x for x in (p[:i], r, p[i + len(r):]) if len(x) >= 2]
                else:
                    nxt.append(p)
            parts = nxt
        out += parts
    return out


def _sim(a: str, b: str) -> float:
    """Token similarity 0..1. Short tokens must match exactly: 'my' is not 'by'."""
    if a == b:
        return 1.0
    if min(len(a), len(b)) <= 3:
        return 0.0
    r = fuzz.ratio(a, b) / 100
    return r if r >= 0.75 else 0.0


def score(ocr_text: str, book: Book) -> float:
    """0..100: how well the spine text and the book explain each other.

    Each word of the OCR is matched to at most one word of the book (title or author) and vice
    versa, weighted by word length. Two numbers come out:
      precision: how much of what is printed on the spine the book accounts for
      recall:    how much of the book's title shows up on the spine
    The score is their harmonic mean, so a short title buried in lots of unexplained text
    (the old 'Kiss' vs 'Kiss Kiss' trap) and a long title with one word matched both score low.
    """
    ref = _ref_tokens(book)
    ocr = _split_glued(tokens(ocr_text), [r for r, _ in ref])
    if not ocr or not ref:
        return 0.0
    pairs = sorted(((_sim(a, r), i, j) for i, a in enumerate(ocr) for j, (r, _) in enumerate(ref)), reverse=True)
    used_o: dict[int, float] = {}
    used_r: dict[int, float] = {}
    for sim, i, j in pairs:
        if sim <= 0:
            break
        if i not in used_o and j not in used_r:
            used_o[i], used_r[j] = sim, sim
    precision = sum(len(ocr[i]) * s_ for i, s_ in used_o.items()) / sum(len(t) for t in ocr)
    title_idx = [j for j, (_, k) in enumerate(ref) if k == "T"]
    if not title_idx:
        return 0.0
    recall = sum(len(ref[j][0]) * used_r.get(j, 0.0) for j in title_idx) / sum(len(ref[j][0]) for j in title_idx)
    if precision + recall == 0:
        return 0.0
    f = 2 * precision * recall / (precision + recall)
    chars = sum(len(t) for t in ocr)
    if precision > 0.99 and recall > 0.99:
        pass  # a short title read exactly ('Dune', '1984') needs no penalty
    elif chars < 5:
        f *= 0.5
    elif chars < 8:
        f *= 0.8
    return float(100 * f)


@dataclass
class Decision:
    status: str  # "confirmed" | "uncertain" | "unread"
    best: Book | None
    score: float
    candidates: list[tuple[Book, float]]  # top 3, best first
    margin: float = 0.0  # top score minus the runner-up's (the full score when there is no runner-up)
    confidence: float | None = None  # calibrated probability of being right, when a RiskRule decided


MIN_CANDIDATE = 40.0  # below this a 'guess' is just noise and showing it misleads


def decide(ocr_text: str, books: list[Book], accept_score: float = 78.0, margin: float = 6.0,
           rule=None, reader_conf: float = 0.0) -> Decision:
    """Hand-set rule by default; with `rule` (an app.risk.RiskRule) the calibrated threshold decides instead."""
    if not normalize(ocr_text):
        return Decision("unread", None, 0.0, [])
    seen: set[str] = set()
    scored: list[tuple[Book, float]] = []
    for b in books:
        # the same work often appears as several editions: keep one so duplicates cannot zero the margin
        ident = f"{normalize(b.title)}|{normalize(b.authors[0]) if b.authors else ''}"
        if ident in seen:
            continue
        seen.add(ident)
        scored.append((b, score(ocr_text, b)))
    scored.sort(key=lambda p: -p[1])
    top = [p for p in scored[:3] if p[1] >= MIN_CANDIDATE]
    if not top:
        return Decision("uncertain", None, 0.0, [])
    best, s1 = top[0]
    s2 = top[1][1] if len(top) > 1 else 0.0
    gap = s1 - s2
    if rule is not None:
        ok, conf = rule.accept(s1, gap, reader_conf)
        return Decision("confirmed" if ok else "uncertain", best, s1, top, gap, conf)
    if s1 >= accept_score and (gap >= margin or len(top) == 1):
        return Decision("confirmed", best, s1, top, gap)
    return Decision("uncertain", best, s1, top, gap)
