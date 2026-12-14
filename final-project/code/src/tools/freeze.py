"""Freeze the labels: write a SHA-256 of every label file (and the split) before any test-split run.

  python -m tools.freeze photos/ --out photos/FROZEN.json
  python -m tools.freeze photos/ --check photos/FROZEN.json     # fails if any label changed since

Put the FROZEN.json hash in the write-up: anyone can then check the answer key was not edited after the results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def digest(dir_: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dir_.glob("*.json"))
            if p.name != "FROZEN.json"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", type=Path)
    g.add_argument("--check", type=Path)
    a = ap.parse_args()
    now = digest(a.dir)
    if a.out:
        total = hashlib.sha256(json.dumps(now, sort_keys=True).encode()).hexdigest()
        a.out.write_text(json.dumps({"files": now, "sha256": total}, indent=1))
        print(f"{len(now)} files frozen, sha256 {total}")
        return 0
    old = json.loads(a.check.read_text())["files"]
    changed = sorted(k for k in set(old) | set(now) if old.get(k) != now.get(k))
    if changed:
        print("changed since freeze: " + ", ".join(changed), file=sys.stderr)
        return 1
    print("labels unchanged since freeze")
    return 0


if __name__ == "__main__":
    sys.exit(main())
