"""Shared scoring: per-spine records -> the study's metrics, with bootstrap intervals that resample SHELVES.

A record is one dict per decision (see tools.evaluate.Record). The fields used here:
  shelf, photo             cluster ids (spines on one shelf are not independent)
  truth                    True for a labelled spine, False for an outline that matches no labelled spine
  found                    the labelled spine got an outline (IoU >= 0.5); always True for truth=False rows
  accepted, correct        accepted = the system named a book; correct = it is the right work
  in_catalogue             the labelled work exists in the catalogue snapshot
  conf                     calibrated confidence if a rule decided, else None
  cer, legible, first_failure
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

FAILURES = ("ok", "missed_outline", "unreadable", "wrong_match", "abstained", "correct_abstention",
            "wrong_accept_not_in_catalogue")


def first_failure(r: dict) -> str:
    """The first stage at which a labelled spine went wrong. Order matters: it is the attribution rule."""
    if not r["found"]:
        return "missed_outline"
    if not r["in_catalogue"]:
        return "wrong_accept_not_in_catalogue" if r["accepted"] else "correct_abstention"
    if r["accepted"] and r["correct"]:
        return "ok"
    cer = r.get("cer")
    if cer is None or cer > 0.5:
        return "unreadable"
    return "wrong_match" if r["accepted"] else "abstained"


def summarise(records: list[dict]) -> dict:
    truth = [r for r in records if r["truth"]]
    spurious = [r for r in records if not r["truth"]]
    n = max(len(truth), 1)
    acc = [r for r in records if r["accepted"]]
    wrong_acc = [r for r in acc if not r["correct"]]
    in_cat = [r for r in truth if r["in_catalogue"]]
    ooc = [r for r in truth if not r["in_catalogue"]]
    cers = [r["cer"] for r in truth if r["found"] and r.get("cer") is not None]
    out = {
        "photos": len({r["photo"] for r in records}), "shelves": len({r["shelf"] for r in records}),
        "spines": len(truth),
        "outline_recall@0.5": sum(r["found"] for r in truth) / n,
        "outline_precision@0.5": (sum(r["found"] for r in truth) / max(sum(r["found"] for r in truth) + len(spurious), 1)),
        "title_cer_mean": float(np.mean(cers)) if cers else None,
        "top1_work_accuracy": sum(bool(r.get("top1_correct")) for r in in_cat) / max(len(in_cat), 1),
        "zero_tap_correct": sum(r["accepted"] and r["correct"] for r in truth) / n,
        "wrong_confident_rate": sum(r["accepted"] and not r["correct"] for r in truth) / n,
        "invented_books": sum(r["accepted"] and r.get("spurious_kind", "invented") == "invented" for r in spurious),
        "duplicate_books": sum(r["accepted"] and r.get("spurious_kind") == "duplicate" for r in spurious),
        "coverage": len(acc) / max(len(records), 1),
        "selective_risk": len(wrong_acc) / len(acc) if acc else None,
        # over labelled books only: the number to quote when the labels are incomplete (Library Dataset); the
        # extra acceptances on unlabelled outlines are reported beside it and estimated by hand (tools.audit)
        "selective_risk_labelled": (sum(r["accepted"] and not r["correct"] for r in truth)
                                    / max(sum(r["accepted"] for r in truth), 1)),
        "extra_accepted": sum(r["accepted"] for r in spurious),
        "catalogue_coverage": len(in_cat) / n,
        "correct_abstention_rate": (sum(not r["accepted"] for r in ooc) / len(ooc)) if ooc else None,
        "first_failure": dict(Counter(first_failure(r) for r in truth)),
    }
    legible = [r for r in truth if r.get("legible", True)]
    if legible and len(legible) < len(truth):
        out["zero_tap_correct_legible"] = sum(r["accepted"] and r["correct"] for r in legible) / len(legible)
    return out


def set_prf(pred: set, true: set) -> tuple[float, float, float]:
    tp = len(pred & true)
    p = tp / len(pred) if pred else (1.0 if not true else 0.0)
    r = tp / len(true) if true else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def set_level(records: list[dict]) -> dict:
    """Per photo: the set of accepted works against the set of true works (in the catalogue), macro-averaged.
    The common metric for systems that do not outline books (whole-shelf VLM, apps, Library Dataset)."""
    by_photo: dict[str, dict] = defaultdict(lambda: {"pred": set(), "true": set()})
    for r in records:
        g = by_photo[r["photo"]]
        if r["truth"] and r["in_catalogue"] and r.get("true_key"):
            g["true"].add(r["true_key"])
        if r["accepted"] and r.get("pred_key"):
            g["pred"].add(r["pred_key"])
    if not by_photo:
        return {"set_precision": None, "set_recall": None, "set_f1": None}
    prf = np.array([set_prf(g["pred"], g["true"]) for g in by_photo.values()])
    return {"set_precision": float(prf[:, 0].mean()), "set_recall": float(prf[:, 1].mean()),
            "set_f1": float(prf[:, 2].mean())}


def cluster_bootstrap(records: list[dict], metric, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(point, low, high): 95% interval of metric(records), resampling whole shelves with replacement."""
    shelves: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        shelves[r["shelf"]].append(r)
    keys = sorted(shelves)
    point = metric(records)
    if len(keys) < 2:
        return point, math.nan, math.nan
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        v = metric([r for i in pick for r in shelves[keys[i]]])
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (math.nan, math.nan)
    return point, float(lo), float(hi)


def paired_difference(a: list[dict], b: list[dict], metric, n_boot: int = 2000, seed: int = 0):
    """metric(b) - metric(a) on the same shelves, resampling shelves jointly: the paired comparison."""
    sa, sb = defaultdict(list), defaultdict(list)
    for r in a:
        sa[r["shelf"]].append(r)
    for r in b:
        sb[r["shelf"]].append(r)
    keys = sorted(set(sa) & set(sb))
    if not keys:
        raise ValueError("the two runs share no shelves")
    point = metric([r for k in keys for r in sb[k]]) - metric([r for k in keys for r in sa[k]])
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        vals.append(metric([r for k in pick for r in sb[k]]) - metric([r for k in pick for r in sa[k]]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def zero_tap(rs: list[dict]) -> float:
    t = [r for r in rs if r["truth"]]
    return sum(r["accepted"] and r["correct"] for r in t) / max(len(t), 1)


def wrong_confident(rs: list[dict]) -> float:
    t = [r for r in rs if r["truth"]]
    return sum(r["accepted"] and not r["correct"] for r in t) / max(len(t), 1)
