"""Every number and figure the paper reports, recomputed from the saved runs: nothing is copied by hand.

    python -m tools.report RUNS_DIR --labels LABEL_DIR --out RUNS_DIR/report

Reads test_o0.jsonl (the full system's test reads, decided by the hand-set rule) and the calibrated rules
risk_crc_a*.json, and writes:
  numbers.json          the accept-rule table (every budget, with 95% shelf-bootstrap intervals), the area under the
                        risk-coverage curve and the calibration error of the confidence model on test
  risk_coverage.png     zero-tap correct and wrong-confident rate against coverage, hand-set and CRC points marked
  reliability.png       predicted confidence against how often the top match is right, on test
  failures.png          a seeded sample of misread spines (with LABEL_DIR, whose labels point at the photos)
No GPU, about a minute.

Note: this tool takes every column from the same saved reads. Two columns differ slightly in definition from the
calibration summary (tools.calibrate), which is what the paper's Accepted and Per photo columns use: Accepted here
is the share of all labelled books, and per-shelf is averaged over shelves with labelled books only.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

from app.risk import RiskRule
from tools.redecide import redecide
from tools.stats import cluster_bootstrap, summarise, wrong_confident, zero_tap

INK, MUTED, FAINT = "#161a18", "#5d6661", "#b8bfbb"
# one marker shape per rule, named in a legend: the four points sit close together, so text beside them overprints
MARKER = {"Hand-set": "o", "CRC 2%": "s", "CRC 5%": "^", "CRC 10%": "D"}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def per_shelf_wrong(records: list[dict]) -> float:
    """Mean over shelves of each shelf's wrong-confident rate: the quantity the CRC rule bounds."""
    by: dict[str, list[dict]] = {}
    for r in records:
        if r["truth"]:
            by.setdefault(r["shelf"], []).append(r)
    return float(np.mean([wrong_confident(v) for v in by.values()])) if by else float("nan")


def ci(records, metric) -> dict:
    point, lo, hi = cluster_bootstrap(records, metric)
    return {"value": round(point, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def rule_row(records: list[dict]) -> dict:
    s = summarise(records)
    labelled = [r for r in records if r["truth"]]
    return {"coverage": round(s["coverage"], 4),
            "accepted_labelled": round(sum(r["accepted"] for r in labelled) / max(len(labelled), 1), 4),
            "zero_tap": ci(records, zero_tap), "wrong_confident": ci(records, wrong_confident),
            "wrong_confident_per_shelf": round(per_shelf_wrong(records), 4),
            "extra_accepted": s["extra_accepted"]}


def confidences(records: list[dict], rule: RiskRule) -> list[tuple[float, bool]]:
    """(confidence, top match right) for every labelled outline the matcher scored."""
    out = []
    for r in records:
        if r["truth"] and r.get("found", True) and r.get("score", 0) > 0:
            _, p = rule.accept(r["score"], r["margin"], r["reader_conf"])
            out.append((float(p), bool(r.get("top1_correct") and r.get("in_catalogue", True))))
    return out


def curve(conf: list[tuple], n_labelled: int):
    """Sweep the threshold: coverage, zero-tap correct and wrong-confident rate, all over labelled books."""
    ps = np.array([c[0] for c in conf])
    ok = np.array([c[1] for c in conf])
    pts = []
    for t in np.unique(np.concatenate([ps, [1.01]])):
        acc = ps >= t
        pts.append((acc.sum() / n_labelled, (acc & ok).sum() / n_labelled, (acc & ~ok).sum() / n_labelled))
    pts.sort()
    return np.array(pts)


def aurc(conf: list[tuple]) -> float:
    """Area under the risk-coverage curve (selective risk among accepted, accepting in confidence order)."""
    order = sorted(conf, key=lambda c: -c[0])
    wrong = np.cumsum([not c[1] for c in order])
    risk = wrong / np.arange(1, len(order) + 1)
    return float(risk.mean()) if len(order) else float("nan")


def ece(conf: list[tuple], bins: int = 10):
    ps = np.array([c[0] for c in conf])
    ok = np.array([c[1] for c in conf], float)
    edges = np.linspace(0, 1, bins + 1)
    rows, err = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ps >= lo) & ((ps < hi) if hi < 1 else (ps <= hi))
        if m.sum():
            rows.append((float(ps[m].mean()), float(ok[m].mean()), int(m.sum())))
            err += m.sum() / len(ps) * abs(ps[m].mean() - ok[m].mean())
    return float(err), rows


def plot_curve(pts, marks: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), dpi=200)
    for ax, col, label in ((axes[0], 1, "Zero-tap correct"), (axes[1], 2, "Wrong-confident rate")):
        ax.plot(pts[:, 0] * 100, pts[:, col] * 100, color=INK, lw=1.4, zorder=2)
        for name, (cov, zt, wc) in marks.items():
            y = zt if col == 1 else wc
            hand = name == "Hand-set"
            ax.plot(cov * 100, y * 100, MARKER.get(name, "o"), ms=5, color=MUTED if hand else INK,
                    mfc="white" if hand else INK, mew=1.1, ls="none", zorder=3, label=name)
        ax.set_xlabel("Books accepted (%)", fontsize=8)
        ax.set_title(label + " (%)", fontsize=8.5, loc="left", color=INK)
        ax.tick_params(labelsize=7, colors=MUTED)
        ax.grid(True, color=FAINT, lw=0.4, alpha=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(0, 100)
    axes[0].legend(loc="lower right", fontsize=6.5, frameon=False, labelcolor=MUTED, handletextpad=0.4,
                   borderaxespad=0.6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_reliability(rows, err: float, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.4, 3.0), dpi=200)
    ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color=FAINT)
    x, y, n = zip(*rows)
    ax.plot(x, y, "-o", color=INK, lw=1.3, ms=3.5)
    ax.set_xlabel("Predicted confidence", fontsize=8)
    ax.set_ylabel("Top match correct", fontsize=8)
    ax.set_title(f"Calibration on test (ECE {err:.3f})", fontsize=8.5, loc="left")
    ax.tick_params(labelsize=7, colors=MUTED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def failure_gallery(records: list[dict], labels: Path, seg_cache: Path, path: Path, n: int = 12, seed: int = 0):
    """Crops of misread spines (top match wrong, read far from the title), with what was read and the truth."""
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from app.config import Settings
    from tools.evaluate import load_dir, prepare
    if not seg_cache.exists():
        return None
    polys = json.loads(seg_cache.read_text())["photos"]
    images = {photo: (img, books) for photo, _shelf, img, books in load_dir(labels)}
    pool = [r for r in records if r["truth"] and r.get("found") and r.get("pred_index") is not None
            and not r.get("top1_correct") and (r.get("cer") or 0) > 0.3 and r["photo"] in polys and r["photo"] in images]
    random.Random(seed).shuffle(pool)
    pick = pool[:n]
    if not pick:
        return None
    # Fixed layout in inches, so text never runs into a neighbour: each cell is a text block (what was read, what
    # the book really is, each wrapped to two lines) with the crop underneath at its own aspect ratio.
    import textwrap
    cols, fig_w, cell_h, img_h, pad, line_h, width = 3, 7.0, 0.95, 0.5, 0.08, 0.085, 50
    cell_w = fig_w / cols
    rowsn = (len(pick) + cols - 1) // cols
    fig = plt.figure(figsize=(fig_w, cell_h * rowsn), dpi=200)

    def wrapped(prefix: str, text: str) -> list[str]:
        out = textwrap.wrap(f"{prefix}: {text}", width=width)
        if len(out) > 2:
            out = [out[0], out[1][: width - 1].rstrip() + "…"]
        return out

    for i, r in enumerate(pick):
        path_img, books = images[r["photo"]]
        img = cv2.imread(str(path_img))
        if img is None:
            continue
        img, _ = prepare(img, books, Settings.from_env().max_side_px)
        poly = np.array(polys[r["photo"]]["polys"][r["pred_index"]])
        x0, y0 = np.maximum(poly.min(0).astype(int), 0)
        x1, y1 = poly.max(0).astype(int)
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        if crop.shape[0] > crop.shape[1]:
            crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        left = (i % cols) * cell_w + pad
        top = cell_h * rowsn - (i // cols) * cell_h - 0.04
        text = [(s, INK) for s in wrapped("read", (r.get("read") or "").strip() or "(nothing)")]
        text += [(s, MUTED) for s in wrapped("true", (r["true_title"] or "").strip())]
        for k, (line, color) in enumerate(text):
            fig.text(left / fig_w, (top - k * line_h) / (cell_h * rowsn), line, fontsize=5.5, va="top", color=color)
        h, w = crop.shape[:2]
        dw = min(cell_w - 2 * pad, img_h * w / h)
        dh = dw * h / w
        ax = fig.add_axes([left / fig_w, (top - len(text) * line_h - 0.04 - dh) / (cell_h * rowsn),
                           dw / fig_w, dh / (cell_h * rowsn)])
        ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), aspect="auto")
        ax.axis("off")
    fig.savefig(path)
    plt.close(fig)
    return len(pick)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("--labels", type=Path, help="label folder (for the failure gallery)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or a.runs / "report"
    out.mkdir(parents=True, exist_ok=True)
    test = load(a.runs / "test_o0.jsonl")
    rules = sorted(a.runs.glob("risk_crc_a*.json"), key=lambda p: float(re.findall(r"a([\d.]+)\.json", p.name)[0]))
    table = {"Hand-set": rule_row(test)}
    for p in rules:
        rule = RiskRule.load(p)
        table[f"CRC {round(rule.alpha * 100)}%"] = rule_row(redecide(test, rule))
    numbers = {"test_labelled_books": sum(r["truth"] for r in test), "rules": table}
    main_rule = next((p for p in rules if "0.05" in p.name), rules[0] if rules else None)
    if main_rule is not None:
        conf = confidences(test, RiskRule.load(main_rule))
        n_lab = sum(r["truth"] for r in test)
        numbers["aurc_labelled"] = round(aurc(conf), 4)
        err, rel = ece(conf)
        numbers["ece"] = round(err, 4)
        numbers["reliability_bins"] = rel
        marks = {name: (row["accepted_labelled"], row["zero_tap"]["value"], row["wrong_confident"]["value"])
                 for name, row in table.items()}
        plot_curve(curve(conf, n_lab), marks, out / "risk_coverage.png")
        plot_reliability(rel, err, out / "reliability.png")
    if a.labels:
        numbers["failure_gallery"] = failure_gallery(test, a.labels, a.runs / "seg_sam3_test.json", out / "failures.png")
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1))
    print(json.dumps({k: v for k, v in numbers.items() if k != "reliability_bins"}, indent=1))
    print("figures in", out)


if __name__ == "__main__":
    main()
