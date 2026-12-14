"""Fit the confidence model on DEV records and pick risk-controlled thresholds on CALIBRATION records (E3).

  python -m tools.calibrate --dev runs/dev_o0.jsonl --calib runs/calib_o0.jsonl --alpha 0.02 0.05 0.10 \
      --delta 0.1 --out runs/risk
  writes, per alpha: runs/risk_crc_a0.05.json  PRIMARY: conformal risk control over shelves, bounds the expected
                                               wrong-confident rate per shelf (valid when spines on a shelf correlate)
                     runs/risk_a0.05.json      secondary: Learn then Test on selective risk, treats spines as
                                               independent, so it can be optimistic on clustered data
  and runs/risk_report.json.

After the test run is frozen, score it (never tune on it):
  python -m tools.calibrate ... --test runs/test_o0.jsonl
Distribution shift (H4): apply the rule unchanged to another collection, then recalibrate on a small share of it:
  python -m tools.calibrate ... --shift runs/library_o0.jsonl --recal-frac 0.2

Records come from tools.evaluate (or tools.library_dataset). Every decision with a candidate counts; an outline
that matches no labelled spine, or a book missing from the catalogue, counts as wrong if accepted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from app.risk import Logistic, RiskRule, crc_threshold, feature_row, ltt_threshold, risk_coverage, start_from_dev


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


SCOPE = "all"


def decisions(records: list[dict]) -> list[dict]:
    """Rows where the system had to decide: an outline was found (missed spines never reach the rule).
    With --scope labelled, only decisions on labelled books: use it when the labels are incomplete (the Library
    Dataset labels only what its authors' own pipeline detected, so a correct read of an unlabelled book would
    otherwise count as an error). The guarantee then covers labelled books; extra acceptances are audited."""
    rows = [r for r in records if r.get("found", True)]
    return [r for r in rows if r["truth"]] if SCOPE == "labelled" else rows


def xyw(rows: list[dict]):
    X = np.array([feature_row(r["score"], r["margin"], r["reader_conf"]) for r in rows]) if rows else np.zeros((0, 3))
    right = np.array([bool(r["truth"] and r["in_catalogue"] and r["top1_correct"]) for r in rows], int)
    has_cand = np.array([r["score"] > 0 for r in rows], bool)
    return X, right, has_cand


def confidences(model: Logistic, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    X, right, has = xyw(rows)
    conf = model.predict(X) if len(X) else np.zeros(0)
    conf = np.where(has, conf, 0.0)  # no candidate: nothing to accept
    return conf, 1 - right


def realised(conf, wrong, lam) -> dict:
    if lam is None:
        return {"coverage": 0.0, "selective_risk": None, "accepted": 0}
    acc = conf >= lam
    n_acc = int(acc.sum())
    return {"coverage": n_acc / max(len(conf), 1), "accepted": n_acc,
            "selective_risk": float(wrong[acc].mean()) if n_acc else None}


def shelf_wcr(conf, wrong, rows, lam) -> dict:
    """Wrong-confident rate averaged over shelves (the quantity CRC bounds) and its spine-pooled version."""
    if lam is None:
        return {"mean_shelf_wcr": 0.0, "coverage": 0.0, "pooled_wcr": 0.0}
    acc = conf >= lam
    per: dict[str, list[int]] = {}
    for r, a_, w_ in zip(rows, acc, wrong):
        per.setdefault(r["shelf"], []).append(int(a_ and w_))
    return {"mean_shelf_wcr": float(np.mean([np.mean(v) for v in per.values()])), "coverage": float(acc.mean()),
            "pooled_wcr": float((acc & (wrong == 1)).mean())}


def hand_set(rows: list[dict]) -> dict:
    acc = [r for r in rows if r["accepted"]]
    wrong = [r for r in acc if not (r["truth"] and r["in_catalogue"] and r["top1_correct"])]
    return {"coverage": len(acc) / max(len(rows), 1), "accepted": len(acc),
            "selective_risk": len(wrong) / len(acc) if acc else None}


def split_photos(rows: list[dict], frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    photos = sorted({r["photo"] for r in rows})
    rng = np.random.default_rng(seed)
    pick = set(rng.choice(photos, size=max(1, int(round(frac * len(photos)))), replace=False).tolist())
    return [r for r in rows if r["photo"] in pick], [r for r in rows if r["photo"] not in pick]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.02, 0.05, 0.10])
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--out", type=Path, default=Path("runs/risk"))
    ap.add_argument("--test", type=Path, default=None)
    ap.add_argument("--shift", type=Path, default=None)
    ap.add_argument("--recal-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-accept", type=int, default=50,
                    help="the test sequence starts at the strictest threshold accepting this many DEV decisions")
    ap.add_argument("--scope", default="all", choices=["all", "labelled"],
                    help="labelled: fit and certify on labelled books only (incomplete labels)")
    a = ap.parse_args()
    global SCOPE
    SCOPE = a.scope

    dev = decisions(load(a.dev))
    X, y, has = xyw(dev)
    if has.sum() < 10 or len(set(y[has].tolist())) < 2:
        print("dev split needs at least 10 decisions with candidates, both right and wrong ones", file=sys.stderr)
        return 1
    model = Logistic().fit(X[has], y[has])
    dev_conf, _ = confidences(model, dev)
    start = start_from_dev(dev_conf, a.min_accept)
    calib = decisions(load(a.calib))
    c_conf, c_wrong = confidences(model, calib)
    report = {"primary": "crc (shelf-level conformal risk control on the wrong-confident rate)", "scope": a.scope,
              "model": {"w": model.w, "b": model.b, "features": ["score/100", "margin/100", "reader_conf"]},
              "dev_decisions": int(has.sum()), "calib_decisions": len(calib), "delta": a.delta,
              "sequence_start": start,
              "calib_curve": risk_coverage(c_conf, c_wrong), "hand_set_calib": hand_set(calib), "rules": []}
    test = decisions(load(a.test)) if a.test else None
    shift = decisions(load(a.shift)) if a.shift else None
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for alpha in a.alpha:
        t = ltt_threshold(c_conf, c_wrong, alpha, a.delta, start)
        rule = RiskRule(model, t["lambda"], alpha, a.delta,
                        note=f"fit on {a.dev.name}, calibrated on {a.calib.name}: {t['accepted']} accepted, "
                             f"{t['errors']} wrong, upper bound {t['ucb']:.4f}")
        path = a.out.with_name(f"{a.out.name}_a{alpha:g}.json")
        rule.save(path)
        entry = {"alpha": alpha, "file": str(path), "calibration": t}
        if test is not None:
            conf, wrong = confidences(model, test)
            entry["test"] = realised(conf, wrong, t["lambda"])
            entry["test"]["held"] = entry["test"]["selective_risk"] is None or entry["test"]["selective_risk"] <= alpha
        if shift is not None:
            conf, wrong = confidences(model, shift)
            entry["shift_unchanged"] = realised(conf, wrong, t["lambda"])
            rc, rest = split_photos(shift, a.recal_frac, a.seed)
            rc_conf, rc_wrong = confidences(model, rc)
            t2 = ltt_threshold(rc_conf, rc_wrong, alpha, a.delta, start)
            conf2, wrong2 = confidences(model, rest)
            entry["shift_recalibrated"] = {"calibration": t2, **realised(conf2, wrong2, t2["lambda"])}
        crc = crc_threshold(c_conf, c_wrong, [r["shelf"] for r in calib], alpha)
        crc_rule = RiskRule(model, crc["lambda"], alpha, 0.0, note=f"conformal risk control over {crc['shelves']} "
                            f"calibration shelves: E[wrong-confident rate per shelf] <= {alpha}")
        crc_path = a.out.with_name(f"{a.out.name}_crc_a{alpha:g}.json")
        crc_rule.save(crc_path)
        entry["crc"] = {"file": str(crc_path), "calibration": crc}
        if test is not None:
            conf, wrong = confidences(model, test)
            entry["crc"]["test"] = shelf_wcr(conf, wrong, test, crc["lambda"])
            entry["crc"]["test"]["held"] = entry["crc"]["test"]["mean_shelf_wcr"] <= alpha
        if shift is not None:
            conf, wrong = confidences(model, shift)
            entry["crc"]["shift_unchanged"] = shelf_wcr(conf, wrong, shift, crc["lambda"])
        report["rules"].append(entry)
    if test is not None:
        report["hand_set_test"] = hand_set(test)
        acc = np.array([r["accepted"] for r in test], bool)
        wr = np.array([not (r["truth"] and r["in_catalogue"] and r["top1_correct"]) for r in test], int)
        report["hand_set_test"]["mean_shelf_wcr"] = shelf_wcr(acc.astype(float), wr, test, 0.5)["mean_shelf_wcr"]
        report["test_curve_aurc"] = risk_coverage(*confidences(model, test))["aurc"]
    rpath = a.out.with_name(f"{a.out.name}_report.json")
    rpath.write_text(json.dumps(report, indent=2))
    printable = {k: v for k, v in report.items() if k != "calib_curve"}
    printable["calib_aurc"] = report["calib_curve"]["aurc"]
    print(json.dumps(printable, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
