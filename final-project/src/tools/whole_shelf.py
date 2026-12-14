"""Ablation A6: the whole-shelf baseline on labelled photos, scored set-level (GPU, Qwen3-VL).

  python -m tools.whole_shelf photos/ --catalog-db data/catalog.db --out runs/test_a6.jsonl \
      [--splits photos/splits.json --split test] [--risk-model runs/risk_a0.05.json]

Compare with the per-spine system on the same photos:
  python -m tools.compare runs/test_a6.jsonl runs/test_o0.jsonl --metric set_f1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from app.config import Settings
from app.matcher import normalize
from tools.evaluate import Truth, load_dir, make_catalog, prepare
from tools.setlevel import label_rows, prediction_row, report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--catalog", default="local")
    ap.add_argument("--catalog-db", type=Path, default=None)
    ap.add_argument("--risk-model", type=Path, default=None)
    ap.add_argument("--splits", type=Path, default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg = Settings.from_env()
    splits = json.loads(a.splits.read_text()) if a.splits else None
    items = load_dir(a.dir, a.split, splits)
    if not items:
        print("no labelled photos", file=sys.stderr)
        return 1
    from app.reader import QwenReader
    from app.whole_shelf import WholeShelfLister

    lister = WholeShelfLister(QwenReader(cfg.qwen_model, 1, cfg.qwen_max_side))
    catalog = make_catalog(a.catalog, cfg, a.catalog_db, None)
    rule = None
    if a.risk_model:
        from app.risk import RiskRule
        rule = RiskRule.load(a.risk_model)
    import asyncio

    records = []
    for photo, shelf, image, books in items:
        image, books = prepare(image, books, cfg.max_side_px)
        truths = [Truth(b, catalog) for b in books]
        keys = {t.key or normalize(t.title) for t in truths if t.in_catalogue}
        records += label_rows(photo, shelf, keys)
        t0 = time.perf_counter()
        listed, raw, ntok = lister.list_books(image)
        secs = time.perf_counter() - t0
        for title, author in listed:
            text = f"{title} {author}".strip()
            found = asyncio.run(catalog.search(text))
            records.append(prediction_row(photo, shelf, text, 0.9 if author else 0.7, found, keys, cfg, rule,
                                          {"mode": "A6", "list_seconds": round(secs, 2), "tokens": ntok}))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r) + "\n" for r in records))
    summary = {"run": {"mode": "A6", "catalog_meta": getattr(catalog, "meta", {})}, **report(records)}
    a.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
