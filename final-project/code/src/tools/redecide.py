"""Apply a calibrated accept rule to records after the fact: no GPU, no re-reading, seconds per run.

Every record keeps the three features the rule uses (top score, margin, reader confidence), so one GPU run with the
hand-set rule can be re-scored under any calibrated rule. This is also how the hand-set and calibrated rules are
compared on exactly the same reads.

  python -m tools.redecide runs/test_o0.jsonl --rule runs/risk_crc_a0.05.json --out runs/test_o0_crc05.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.risk import RiskRule
from tools.stats import first_failure


def redecide(records: list[dict], rule: RiskRule) -> list[dict]:
    out = []
    for r in records:
        r = dict(r)
        if r.get("found", True) and r.get("score", 0) > 0:
            ok, conf = rule.accept(r["score"], r["margin"], r["reader_conf"])
        else:
            ok, conf = False, None
        r["accepted"], r["conf"] = bool(ok), conf
        r["correct"] = bool(ok and r["truth"] and r["in_catalogue"] and r.get("top1_correct"))
        if r["truth"]:
            r["pred_key"] = (r.get("true_key") if r["correct"] else r.get("top1_key")) if ok else None
            r["first_failure"] = first_failure(r)
        else:
            r["pred_key"] = r.get("top1_key") if ok else None
            if ok:
                r.setdefault("spurious_kind", "invented")
        out.append(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", type=Path)
    ap.add_argument("--rule", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from tools.evaluate import report
    recs = [json.loads(line) for line in a.records.read_text().splitlines() if line.strip()]
    new = redecide(recs, RiskRule.load(a.rule))
    a.out.write_text("".join(json.dumps(r) + "\n" for r in new))
    summary = {"source": str(a.records), "rule": str(a.rule), **report(new, [])}
    a.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("zero_tap_correct", "zero_tap_correct_ci95", "wrong_confident_rate",
                                             "selective_risk_labelled", "coverage", "first_failure")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
