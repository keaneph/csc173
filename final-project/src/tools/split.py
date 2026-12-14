"""Assign every physical SHELF (not photo) to dev, calib or test, once, and never reshuffle.

  python -m tools.split photos/ --out photos/splits.json [--fractions 0.34 0.33 0.33] [--seed 0]
  python -m tools.split lib_labels/ --key section --out lib_labels/sections.json   # whole library sections apart:
                                                                                  # the distribution-shift test (H4)

  python -m tools.split lib_labels/ --out splits.json --burn-from runs/smoke_o0.jsonl
      moves every shelf that appears in those records out of its split into "burned": photos already looked at
      while developing (a smoke test) must never be scored as test data. Use it whenever that happens.

Shelves are dealt out largest first into whichever split is furthest below its share of spines, so each split
gets about the same number of spines. Refuses to overwrite an existing file unless --force: changing the split
after looking at results would leak the test set.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

SPLITS = ("dev", "calib", "test")


def assign(spines_per_shelf: dict[str, int], fractions=(0.34, 0.33, 0.33), seed: int = 0) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    shelves = list(spines_per_shelf)
    rng.shuffle(shelves)  # random order among equal sizes
    shelves.sort(key=lambda s: -spines_per_shelf[s])
    total = sum(spines_per_shelf.values()) or 1
    got = dict.fromkeys(SPLITS, 0)
    out = {}
    for s in shelves:
        need = {k: fractions[i] * total - got[k] for i, k in enumerate(SPLITS)}
        k = max(SPLITS, key=lambda x: need[x])
        out[s] = k
        got[k] += spines_per_shelf[s]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fractions", type=float, nargs=3, default=[0.34, 0.33, 0.33])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--key", default="shelf", help="label field to keep together: shelf (default) or section")
    ap.add_argument("--burn-from", type=Path, nargs="*", default=None,
                    help="records files whose shelves were seen during development: retire them to 'burned'")
    a = ap.parse_args()
    if a.burn_from:
        if not a.out.exists():
            print(f"{a.out} does not exist: make the split first", file=sys.stderr)
            return 1
        data = json.loads(a.out.read_text())
        mapping = data["assign"] if "assign" in data else data
        seen = set()
        for f in a.burn_from:
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    seen.add(r.get(a.key) if a.key != "shelf" else r.get("shelf"))
        moved = {s_: mapping[s_] for s_ in seen if s_ in mapping and mapping[s_] != "burned"}
        for s_ in moved:
            mapping[s_] = "burned"
        a.out.write_text(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False))
        print(json.dumps({"burned_now": moved, "burned_total": sum(v == "burned" for v in mapping.values())}, indent=1))
        return 0
    if a.out.exists() and not a.force:
        print(f"{a.out} exists: the split is frozen (use --force only before any test run)", file=sys.stderr)
        return 1
    counts: Counter = Counter()
    for label in sorted(a.dir.glob("*.json")):
        if label.name == a.out.name:
            continue
        try:
            data = json.loads(label.read_text())
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and "books" in data:
            counts[data.get(a.key) or (label.stem if a.key == "shelf" else "?")] += len(data["books"])
    if not counts:
        print("no labels found", file=sys.stderr)
        return 1
    splits = assign(dict(counts), tuple(a.fractions), a.seed)
    a.out.write_text(json.dumps(splits if a.key == "shelf" else {"key": a.key, "assign": splits}, indent=1,
                                sort_keys=True, ensure_ascii=False))
    per = Counter()
    for s, k in splits.items():
        per[k] += counts[s]
    print(json.dumps({"shelves": Counter(splits.values()), "spines": per}, indent=1, default=dict))
    return 0


if __name__ == "__main__":
    sys.exit(main())
