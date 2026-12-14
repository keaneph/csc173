"""Plain data types shared by the pipeline, the store and the API."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any


@dataclass
class Book:
    key: str  # stable id within its source, e.g. an Open Library work key
    title: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    cover_url: str | None = None
    pages: int | None = None
    subjects: list[str] = field(default_factory=list)
    source: str = "openlibrary"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Book":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Spine status, in the order a spine moves through the pipeline:
#   found      outline detected, nothing read yet
#   unread     no usable text on the spine
#   read       text read, lookup pending
#   confirmed  matched to a book with a clear margin   (glows blue)
#   uncertain  best guess only; candidates offered     (glows amber)
#   failed     lookup failed (network / catalogue)     (glows grey)
#   corrected  the user picked the book                (glows blue)
SPINE_STATUSES = ("found", "unread", "read", "confirmed", "uncertain", "failed", "corrected")


@dataclass
class Spine:
    idx: int
    polygon: list[list[float]]
    row: int
    order: int  # reading order across the whole shelf: rows top to bottom, left to right
    text: str = ""
    ocr_conf: float = 0.0
    status: str = "found"
    score: float = 0.0
    book: Book | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)  # {"book": {...}, "score": float}
    error: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)  # dev info: timings, reader, catalogue calls

    def to_dict(self, *, polygon: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "idx": self.idx,
            "row": self.row,
            "order": self.order,
            "text": self.text,
            "ocr_conf": round(self.ocr_conf, 3),
            "status": self.status,
            "score": round(self.score, 1),
            "book": self.book.to_dict() if self.book else None,
            "candidates": self.candidates,
            "error": self.error,
            "metrics": self.metrics,
        }
        if polygon:
            out["polygon"] = [[round(x, 1), round(y, 1)] for x, y in self.polygon]
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Spine":
        book = Book.from_dict(data["book"]) if data.get("book") else None
        return cls(
            idx=data["idx"],
            polygon=data.get("polygon", []),
            row=data["row"],
            order=data["order"],
            text=data.get("text", ""),
            ocr_conf=data.get("ocr_conf", 0.0),
            status=data.get("status", "found"),
            score=data.get("score", 0.0),
            book=book,
            candidates=data.get("candidates", []),
            error=data.get("error"),
            metrics=data.get("metrics", {}),
        )
