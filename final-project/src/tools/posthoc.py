"""Experiments that reuse a finished run's reads, so they need no GPU (the reads are saved in each record).

  python -m tools.posthoc a5 RUN.jsonl
      Ablation A5, no catalogue: is the raw read alone the right title? Exact (CER 0) and near (CER <= 0.1).
  python -m tools.posthoc openset RUN.jsonl --catalog-db HOLDOUT.db [--rule risk_crc_a0.05.json]
      Open set: match the same reads against a catalogue missing 10% of the books. A book that is not in the
      catalogue can only be abstained on or named wrongly, so this measures how often the system invents one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.local_catalog import LocalCatalog
from app.matcher import decide
from app.risk import RiskRule
from tools.stats import cluster_bootstrap


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def labelled_reads(records: list[dict]) -> list[dict]:
    """One record per labelled book that has an outline (the reads A5 and the open-set test are about)."""
    return [r for r in records if r.get("truth") and r.get("found") and r.get("true_title")]


def a5(records: list[dict]) -> dict:
    rows = labelled_reads(records)
    if not rows:
        return {"n": 0}
    exact = [{"shelf": r["shelf"], "v": float((r.get("cer") if r.get("cer") is not None else 1.0) == 0.0)} for r in rows]
    near = [{"shelf": r["shelf"], "v": float((r.get("cer") if r.get("cer") is not None else 1.0) <= 0.1)} for r in rows]
    out = {"n": len(rows)}
    for name, vals in (("raw_read_exact_title", exact), ("raw_read_near_title_cer_le_0.1", near)):
        mean, lo, hi = cluster_bootstrap(vals, lambda xs: sum(x["v"] for x in xs) / len(xs))
        out[name] = {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    return out


def openset(records: list[dict], catalog: LocalCatalog, rule: RiskRule | None,
            accept_score: float = 78.0, margin: float = 6.0) -> dict:
    rows = []
    for r in labelled_reads(records):
        books, _ = catalog.lookup(r.get("read") or "")
        d = decide(r.get("read") or "", books, accept_score, margin, rule, r.get("reader_conf") or 0.0)
        top = d.candidates[0][0] if d.candidates else None
        in_cat = bool(r.get("true_key")) and catalog.has(r["true_key"])
        accepted = d.status == "confirmed"
        right = bool(accepted and top is not None and in_cat and top.key == catalog.resolve(r["true_key"]))
        rows.append({"shelf": r["shelf"], "in_cat": in_cat, "accepted": accepted, "right": right})

    def rate(sub, f):
        if not sub:
            return None
        mean, lo, hi = cluster_bootstrap(sub, lambda xs: sum(f(x) for x in xs) / len(xs))
        return {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(sub)}

    held = [x for x in rows if not x["in_cat"]]
    kept = [x for x in rows if x["in_cat"]]
    return {
        "rule": "calibrated" if rule else "hand-set",
        "books_in_catalogue": rate(kept, lambda x: x["right"]),                      # zero-tap correct
        "wrong_confident_in_catalogue": rate(kept, lambda x: x["accepted"] and not x["right"]),
        "missing_books_named_anyway": rate(held, lambda x: x["accepted"]),          # always wrong
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("a5", help="no-catalogue ablation from saved reads")
    p.add_argument("run")
    p = sub.add_parser("openset", help="re-match saved reads against a hold-out catalogue")
    p.add_argument("run")
    p.add_argument("--catalog-db", required=True)
    p.add_argument("--rule", help="calibrated rule JSON (risk_crc_a*.json); default: the hand-set rule")
    a = ap.parse_args()
    recs = load(a.run)
    if a.cmd == "a5":
        out = a5(recs)
    else:
        out = openset(recs, LocalCatalog(Path(a.catalog_db)), RiskRule.load(a.rule) if a.rule else None)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
