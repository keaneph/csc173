"""tools.report: every reported number is recomputed from the saved runs, and the figures render."""

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from app.risk import Logistic, RiskRule
from tools import report
from tools.redecide import redecide

ROOT = Path(__file__).resolve().parents[1]


def _records(n_shelves=12, per=20, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for s in range(n_shelves):
        for i in range(per):
            good = rng.random() < 0.75
            score = float(rng.uniform(80, 100) if good else rng.uniform(40, 85))
            out.append({"photo": f"p{s}.jpg", "shelf": f"s{s}", "truth": True, "found": True, "in_catalogue": True,
                        "true_title": f"Book {i}", "true_key": f"k{i}", "read": f"Book {i}" if good else "zzz",
                        "cer": 0.0 if good else 0.9, "score": score, "margin": float(rng.uniform(0, 30)),
                        "reader_conf": float(rng.uniform(0.6, 1)), "top1_correct": good, "top1_key": f"k{i}",
                        "accepted": score >= 90, "correct": score >= 90 and good, "pred_index": i})
        out.append({"photo": f"p{s}.jpg", "shelf": f"s{s}", "truth": False, "found": True, "in_catalogue": True,
                    "score": 95.0, "margin": 20.0, "reader_conf": 0.9, "top1_key": "x", "accepted": True,
                    "correct": False, "pred_index": per})
    return out


def _rule(alpha, threshold):
    return RiskRule(Logistic(w=[6.0, 2.0, 1.0], b=-6.0), threshold, alpha, 0.1)


def test_metrics_match_definitions():
    recs = _records()
    rule = _rule(0.05, 0.6)
    conf = report.confidences(recs, rule)
    assert len(conf) == sum(r["truth"] for r in recs)
    pts = report.curve(conf, len(conf))
    assert np.all(np.diff(pts[:, 0]) >= 0) and pts[-1, 0] == 1.0          # coverage sweeps to everything
    assert np.allclose(pts[:, 1] + pts[:, 2], pts[:, 0])                  # correct + wrong = accepted
    err, rows = report.ece(conf)
    assert 0 <= err <= 1 and sum(n for *_, n in rows) == len(conf)
    row = report.rule_row(redecide(recs, rule))
    assert row["zero_tap"]["ci95"][0] <= row["zero_tap"]["value"] <= row["zero_tap"]["ci95"][1]
    assert row["extra_accepted"] >= 0
    # perfect ranking gives zero area; random ranking does not
    assert report.aurc([(1.0, True), (0.9, True), (0.1, False)]) < report.aurc([(1.0, False), (0.9, True), (0.1, True)])


def test_cli_end_to_end(tmp_path):
    runs, labels = tmp_path / "runs", tmp_path / "labels"
    runs.mkdir(), labels.mkdir()
    recs = _records(n_shelves=6)
    (runs / "test_o0.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    for a, t in ((0.02, 0.9), (0.05, 0.7), (0.10, 0.5)):
        _rule(a, t).save(runs / f"risk_crc_a{a}.json")
    polys = {}
    for s in range(6):
        img = np.full((400, 900, 3), 230, np.uint8)
        cv2.imwrite(str(labels / f"p{s}.jpg"), img)
        (labels / f"p{s}.json").write_text(json.dumps({"image": str(labels / f"p{s}.jpg"), "shelf": f"s{s}",
                                                       "books": [{"title": f"Book {i}"} for i in range(20)]}))
        polys[f"p{s}.jpg"] = {"polys": [[[40 * i, 10], [40 * i + 30, 10], [40 * i + 30, 390], [40 * i, 390]]
                                        for i in range(21)]}
    (runs / "seg_sam3_test.json").write_text(json.dumps({"photos": polys}))
    r = subprocess.run([sys.executable, "-m", "tools.report", str(runs), "--labels", str(labels)],
                       cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert r.returncode == 0, r.stderr
    out = runs / "report"
    nums = json.loads((out / "numbers.json").read_text())
    assert list(nums["rules"]) == ["Hand-set", "CRC 2%", "CRC 5%", "CRC 10%"]
    cov = [nums["rules"][k]["coverage"] for k in ("CRC 2%", "CRC 5%", "CRC 10%")]
    assert cov == sorted(cov)                                              # looser budget accepts more
    assert nums["failure_gallery"] and nums["failure_gallery"] > 0
    for f in ("risk_coverage.png", "reliability.png", "failures.png"):
        assert (out / f).stat().st_size > 5000
