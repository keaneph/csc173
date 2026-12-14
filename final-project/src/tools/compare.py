"""Paired comparison of two runs on the same shelves: B minus A, with a shelf-level bootstrap interval.

  python -m tools.compare runs/test_o0.jsonl runs/test_o1.jsonl        # e.g. the gain from perfect outlines
  python -m tools.compare runs/test_a4.jsonl runs/test_o0.jsonl --metric set_f1

Metrics: zero_tap (default), wrong_confident, set_f1, top1. The interval excludes 0 -> the difference is
unlikely to be noise at the 5% level (apply the Holm correction across hypotheses when reporting).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tools.calibrate import load
from tools.stats import paired_difference, set_level, wrong_confident, zero_tap


def top1(rs):
    t = [r for r in rs if r["truth"] and r["in_catalogue"]]
    return sum(bool(r.get("top1_correct")) for r in t) / max(len(t), 1)


METRICS = {"zero_tap": zero_tap, "wrong_confident": wrong_confident, "top1": top1,
           "set_f1": lambda rs: set_level(rs)["set_f1"] or 0.0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--metric", default="zero_tap", choices=sorted(METRICS))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    x = ap.parse_args()
    a, b = load(x.a), load(x.b)
    fn = METRICS[x.metric]
    d, lo, hi = paired_difference(a, b, fn, x.boot, x.seed)
    print(json.dumps({"metric": x.metric, "a": str(x.a), "b": str(x.b), "a_value": fn(a), "b_value": fn(b),
                      "b_minus_a": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)],
                      "excludes_zero": lo > 0 or hi < 0}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
