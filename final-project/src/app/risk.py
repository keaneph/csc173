"""Risk-controlled accept rule: a calibrated confidence plus a threshold with a finite-sample error bound.

The hand-set rule (score >= 78 and margin >= 6) is a guess. This module replaces it with:
  1. a confidence c in [0, 1] from a small logistic model on three features of each spine's decision
     (top alignment score, margin to the runner-up, reader confidence), fitted on the DEV split;
  2. a threshold lambda chosen on a separate CALIBRATION split, two ways:
     crc_threshold (primary): conformal risk control over SHELVES; bounds the expected wrong-confident rate per
     shelf, and stays valid when the spines on a shelf are correlated (they are: see the project document);
     ltt_threshold (secondary): Learn then Test (Angelopoulos et al.):
     thresholds are tested from strictest to loosest (fixed-sequence testing), and lambda is the loosest one whose
     Clopper-Pearson upper bound on selective risk (wrong / accepted) is <= alpha at level delta.
     With probability >= 1 - delta over the calibration draw, the selective risk on new shelves from the same
     distribution is <= alpha. Different shelves (distribution shift) void the guarantee: that is hypothesis H4.

Pure numpy and math, so it runs anywhere and is easy to audit.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

FEATURES = ("score", "margin", "reader_conf")


def feature_row(score: float, margin: float, reader_conf: float) -> list[float]:
    return [score / 100.0, margin / 100.0, float(reader_conf or 0.0)]


# --- exact binomial bound -------------------------------------------------------------------------

def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space so large n stays accurate."""
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
             for i in range(0, k + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def clopper_pearson_upper(k: int, n: int, delta: float) -> float:
    """One-sided upper (1 - delta) bound on a binomial rate after k errors in n trials."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(80):  # bisection: find p with P(X <= k | p) = delta
        mid = (lo + hi) / 2
        if _binom_cdf(k, n, mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


# --- confidence model -----------------------------------------------------------------------------

@dataclass
class Logistic:
    w: list[float] = field(default_factory=lambda: [0.0] * len(FEATURES))
    b: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, l2: float = 1e-2, iters: int = 50) -> "Logistic":
        """Newton's method with a small ridge penalty (the penalty also keeps separable data finite)."""
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        Xb = np.hstack([X, np.ones((len(X), 1))])
        theta = np.zeros(Xb.shape[1])
        reg = l2 * np.eye(Xb.shape[1])
        reg[-1, -1] = 0.0
        for _ in range(iters):
            p = 1 / (1 + np.exp(-np.clip(Xb @ theta, -30, 30)))
            grad = Xb.T @ (p - y) + reg @ theta
            hess = Xb.T @ (Xb * (p * (1 - p))[:, None]) + reg + 1e-9 * np.eye(len(theta))
            step = np.linalg.solve(hess, grad)
            theta -= step
            if np.abs(step).max() < 1e-8:
                break
        self.w, self.b = theta[:-1].tolist(), float(theta[-1])
        return self

    def predict(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        return 1 / (1 + np.exp(-np.clip(X @ np.asarray(self.w) + self.b, -30, 30)))


# --- threshold choice -----------------------------------------------------------------------------

GRID = np.round(np.arange(0.999, 0.0, -0.001), 3)  # candidate thresholds, fixed before seeing any data


def start_from_dev(dev_conf, min_accept: int = 50) -> float:
    """Where the test sequence begins: the strictest grid threshold that accepts at least `min_accept` DEV decisions.

    Fixed-sequence testing stops at the first threshold it cannot certify, so starting where almost nothing is
    accepted (one spine cannot certify 5%) would stop at once. Choosing the start on the dev split keeps the
    sequence independent of the calibration data, which is what makes the procedure valid."""
    dev_conf = np.asarray(dev_conf, float)
    for lam in GRID:
        if (dev_conf >= lam).sum() >= min_accept:
            return float(lam)
    return float(GRID[-1])


def ltt_threshold(conf, wrong, alpha: float, delta: float = 0.1, start: float | None = None) -> dict:
    """Loosest grid threshold whose upper bound on selective risk is <= alpha, by fixed-sequence testing.

    conf: confidence of every decision in the calibration split (spines with no candidate get 0).
    wrong: 1 if accepting that decision would be wrong (wrong work, book not in catalogue, invented outline).
    start: first threshold tested (from start_from_dev); the sequence then walks down the fixed grid.
    Returns lambda = None when the first threshold cannot be certified: then the rule abstains on everything.
    """
    conf = np.asarray(conf, float)
    wrong = np.asarray(wrong, int)
    n = len(conf)
    best = {"lambda": None, "accepted": 0, "errors": 0, "ucb": 1.0}
    grid = GRID if start is None else GRID[GRID <= start + 1e-12]
    for lam in grid:
        acc = conf >= lam
        k, m = int(wrong[acc].sum()), int(acc.sum())
        if m == 0:
            continue  # nothing accepted yet: no claim is made, so nothing is tested
        ucb = clopper_pearson_upper(k, m, delta)
        if ucb > alpha:
            break  # fixed-sequence testing stops at the first failure
        best = {"lambda": float(lam), "accepted": m, "errors": k, "ucb": ucb}
    best.update(alpha=alpha, delta=delta, n=n, coverage=best["accepted"] / n if n else 0.0, start=start)
    return best


def crc_threshold(conf, wrong, groups, alpha: float) -> dict:
    """Conformal risk control (Angelopoulos et al.) with the SHELF as the exchangeable unit.

    The loss of shelf g at threshold lambda is its wrong-confident rate: wrong accepted decisions / decisions on g.
    That loss can only fall as lambda rises, which is what CRC needs. lambda-hat is the loosest grid threshold with
        (sum_g L_g(lambda) + 1) / (n + 1) <= alpha        (losses in [0, 1], n shelves)
    and then E[wrong-confident rate on a new shelf] <= alpha. Unlike the spine-level binomial bound in
    ltt_threshold, this stays valid when spines on one shelf fail together (one blurry photo spoils many); the
    guarantee is in expectation over shelves rather than with probability 1 - delta.
    """
    conf = np.asarray(conf, float)
    wrong = np.asarray(wrong, int)
    groups = np.asarray(groups)
    keys = sorted(set(groups.tolist()))
    idx = [np.flatnonzero(groups == k) for k in keys]
    n = len(keys)
    best = {"lambda": None, "bound": 1.0, "mean_shelf_loss": None, "coverage": 0.0}
    for lam in GRID:  # strict -> loose; the bound only grows, so stop at the first miss
        acc = conf >= lam
        losses = [float((wrong[i] & acc[i]).sum()) / max(len(i), 1) for i in idx]
        bound = (sum(losses) + 1.0) / (n + 1)
        if bound > alpha:
            break
        best = {"lambda": float(lam), "bound": bound, "mean_shelf_loss": float(np.mean(losses)),
                "coverage": float(acc.mean()) if len(acc) else 0.0}
    best.update(alpha=alpha, shelves=n, method="crc-shelf")
    return best


def risk_coverage(conf, wrong) -> dict:
    """Selective risk at every coverage level, best confidence first, and the area under the curve (AURC)."""
    conf = np.asarray(conf, float)
    wrong = np.asarray(wrong, float)
    keep = conf > 0
    order = np.argsort(-conf[keep], kind="stable")
    w = wrong[keep][order]
    n_all = len(conf)
    if len(w) == 0:
        return {"coverage": [], "risk": [], "aurc": None}
    k = np.arange(1, len(w) + 1)
    risk = np.cumsum(w) / k
    coverage = k / n_all
    return {"coverage": coverage.tolist(), "risk": risk.tolist(), "aurc": float(risk.mean())}


# --- the rule the pipeline uses -------------------------------------------------------------------

@dataclass
class RiskRule:
    model: Logistic
    threshold: float | None
    alpha: float
    delta: float
    note: str = ""

    def confidence(self, score: float, margin: float, reader_conf: float) -> float:
        return float(self.model.predict([feature_row(score, margin, reader_conf)])[0])

    def accept(self, score: float, margin: float, reader_conf: float) -> tuple[bool, float]:
        c = self.confidence(score, margin, reader_conf)
        return (self.threshold is not None and c >= self.threshold), c

    def save(self, path: str | Path) -> None:
        d = {"model": asdict(self.model), "threshold": self.threshold, "alpha": self.alpha, "delta": self.delta,
             "features": list(FEATURES), "note": self.note}
        Path(path).write_text(json.dumps(d, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "RiskRule":
        d = json.loads(Path(path).read_text())
        return cls(Logistic(**d["model"]), d["threshold"], d["alpha"], d["delta"], d.get("note", ""))
