"""Settings, read once from SHELF_* environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(f"SHELF_{name}")
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    # Storage and static files
    data_dir: Path = ROOT / "data"
    web_dir: Path = ROOT / "src" / "web"
    samples_dir: Path = ROOT / "samples"

    # Pipeline backends
    segmenter: str = "classical"  # "classical" (CPU, no weights) | "sam3" (CUDA GPU)
    reader: str = "rapidocr"  # "rapidocr" (CPU) | "qwen" (Qwen3-VL, GPU): who reads each spine
    qwen_model: str = "Qwen/Qwen3-VL-4B-Instruct"
    qwen_batch: int = 8  # spines read per model call: the main speed knob (raise until the GPU runs out of memory)
    qwen_max_side: int = 640  # crop size sent to the model in pixels: smaller = faster, larger = more detail
    tiles: int = 1  # SHELF_TILES=2 segments a 2x2 grid of overlapping tiles: better for big photos of long shelves
    catalog: str = "openlibrary"  # "openlibrary" (live API) | "local" (frozen dump index) | "fake" (offline demo)
    catalog_db: Path = ROOT / "data" / "catalog.db"  # the frozen index, for catalog="local" (tools.build_catalog)
    risk_model: Path | None = None  # calibrated accept rule from tools.calibrate; None = hand-set rule below
    contact_email: str | None = None  # sent in the User-Agent: 3 req/s instead of 1 req/s
    google_books_key: str | None = None  # optional second catalogue

    # Upload limits
    max_upload_mb: int = 25
    max_side_px: int = 3200  # larger photos are downscaled on upload; this copy is also what the browser shows

    # Matching. These are first guesses: tune them with tools/evaluate.py --tune.
    min_ocr_conf: float = 0.35
    accept_score: float = 78.0
    accept_margin: float = 6.0

    # Lookups
    lookup_concurrency: int = 6
    cache_ttl_days: int = 30

    demo: bool = False  # exposes POST /api/demo (needs the fake catalogue)

    @classmethod
    def from_env(cls) -> "Settings":
        base = cls()
        catalog = (_env("CATALOG", base.catalog) or base.catalog).lower()
        return cls(
            data_dir=Path(_env("DATA_DIR", str(base.data_dir))),
            segmenter=(_env("SEGMENTER", base.segmenter) or base.segmenter).lower(),
            reader=(_env("READER", base.reader) or base.reader).lower(),
            qwen_model=_env("QWEN_MODEL", base.qwen_model) or base.qwen_model,
            qwen_batch=int(_env("QWEN_BATCH", str(base.qwen_batch))),
            qwen_max_side=int(_env("QWEN_MAX_SIDE", str(base.qwen_max_side))),
            tiles=int(_env("TILES", str(base.tiles))),
            catalog=catalog,
            catalog_db=Path(_env("CATALOG_DB", str(base.catalog_db))),
            risk_model=Path(_env("RISK_MODEL")) if _env("RISK_MODEL") else None,
            contact_email=_env("CONTACT_EMAIL"),
            google_books_key=_env("GOOGLE_BOOKS_KEY"),
            max_upload_mb=int(_env("MAX_UPLOAD_MB", str(base.max_upload_mb))),
            min_ocr_conf=float(_env("MIN_OCR_CONF", str(base.min_ocr_conf))),
            accept_score=float(_env("ACCEPT_SCORE", str(base.accept_score))),
            accept_margin=float(_env("ACCEPT_MARGIN", str(base.accept_margin))),
            demo=(_env("DEMO", "1" if catalog == "fake" else "0") == "1"),
        )
