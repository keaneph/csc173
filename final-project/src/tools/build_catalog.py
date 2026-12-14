"""Build the frozen catalogue index. See app/local_catalog.py for why.

  # Open Library monthly dumps (download both from https://openlibrary.org/developers/dumps):
  python -m tools.build_catalog --works ol_dump_works_latest.txt.gz --authors ol_dump_authors_latest.txt.gz \
      --out data/catalog.db --dump-date 2026-10-31

  # Any CSV with title and author columns (e.g. the Library Dataset's library_books.csv):
  python -m tools.build_catalog --csv data/target_lists/library_books.csv --key-prefix lib --out data/library.db

Record the dump date and the printed SHA-256 of the .db in every results file.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from app.local_catalog import build_from_csv, build_from_ol_dump


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--works", type=Path)
    ap.add_argument("--authors", type=Path)
    ap.add_argument("--dump-date", default="unknown")
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--key-prefix", default="csv")
    ap.add_argument("--title-col", default="title")
    ap.add_argument("--author-col", default="author")
    ap.add_argument("--holdout-frac", type=float, default=0.0,
                    help="CSV only: leave this seeded share of books out, to test books missing from the catalogue")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.csv:
        n = build_from_csv(a.out, a.csv, a.key_prefix, a.title_col, a.author_col, a.holdout_frac, a.seed)
    elif a.works and a.authors:
        n = build_from_ol_dump(a.out, a.works, a.authors, a.dump_date)
    else:
        ap.error("give --csv, or both --works and --authors")
    print(f"{n} works -> {a.out}\nsha256 {sha256(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
