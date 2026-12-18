"""Scoring shared by every system (S0 copy, S1 dictionary, S2 ByT5).

Units are the annotated input tokens of each pair (a merged F6 token like "maona" is one unit
whose gold form is "mao na"). Generated sentences are aligned back to these units.

ERR = (units fixed - correct units wrongly changed) / units that needed fixing
"""
import csv, json, re
from collections import Counter, defaultdict

try:
    from rapidfuzz.distance import Levenshtein
    _dist = Levenshtein.distance
except ImportError:                      # slow fallback, only used if rapidfuzz is missing
    def _dist(a, b):
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------- S0 and S1 ----------
def load_dictionary(path="data/processed/dictionary.csv"):
    with open(path, encoding="utf-8") as f:
        return {r["short"]: r["full"] for r in csv.DictReader(f)}

def dictionary_token(token, dictionary):
    pre, core, suf = re.fullmatch(r"([.,!?]*)(.*?)([.,!?]*)", token).groups()
    return pre + dictionary.get(core.lower(), core) + suf

def baseline_units(rows, dictionary=None):
    """S0 when dictionary is None, else S1. Returns (sentences, units)."""
    units = [[t if dictionary is None else dictionary_token(t, dictionary) for t in r["tokens"]] for r in rows]
    return [" ".join(u) for u in units], units


# ---------- alignment of generated text to input units ----------
def align_prediction(row, prediction):
    """Split the generated sentence into one span per input unit (min total character edits)."""
    source, gold = row["tokens"], row["norm"]
    if prediction == row["original"]:
        return list(source)
    if prediction == row["normalized"]:
        return list(gold)
    words = prediction.split()
    n, m = len(source), len(words)
    previous = {0: (0, 0)}
    backpointers = []
    for i, expected in enumerate(gold):
        width = len(expected.split())
        last = i == n - 1
        current, pointers = {}, {}
        for j, prev_cost in previous.items():
            ks = [m] if last else range(j, min(m, j + width + 3) + 1)   # last unit takes the rest
            for k in ks:
                span = " ".join(words[j:k])
                cost = (prev_cost[0] + _dist(expected, span), prev_cost[1] + abs((k - j) - width))
                if k not in current or cost < current[k]:
                    current[k], pointers[k] = cost, j
        previous = current
        backpointers.append(pointers)
    aligned, k = [], m
    for i in range(n - 1, -1, -1):
        j = backpointers[i][k]
        aligned.append(" ".join(words[j:k]))
        k = j
    return list(reversed(aligned))


# ---------- metrics ----------
def evaluate(rows, predictions, known_units=None):
    """Returns (metrics dict, per-family DataFrame-ready list, unit records, sentence records)."""
    c = Counter()
    fam = defaultdict(Counter)
    unit_records, sentence_records = [], []
    for idx, (row, pred) in enumerate(zip(rows, predictions)):
        units = list(known_units[idx]) if known_units is not None else align_prediction(row, pred)
        ok_sent = pred == row["normalized"]
        c["sentences"] += 1
        c["sentence_correct"] += ok_sent
        sentence_records.append({"id": row["id"], "original": row["original"], "expected": row["normalized"],
                                 "predicted": pred, "correct": ok_sent})
        for pos, (src, gold, out, f) in enumerate(zip(row["tokens"], row["norm"], units, row["family"])):
            needed, changed, correct = src != gold, src != out, out == gold
            c["needed"] += needed; c["clean"] += not needed
            c["fixed"] += needed and correct
            c["over"] += (not needed) and changed
            c["tp"] += needed and changed; c["fp"] += (not needed) and changed; c["fn"] += needed and not changed
            if needed:
                fam[f]["needed"] += 1; fam[f]["fixed"] += correct
            cat = ("correct" if correct else "overcorrection" if not needed
                   else "missed" if not changed else "wrong_expansion")
            unit_records.append({"id": row["id"], "position": pos, "family": f, "input": src,
                                 "expected": gold, "predicted": out, "category": cat})
    pr = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    rc = c["tp"] / c["needed"] if c["needed"] else 0.0
    metrics = {
        "ERR": (c["fixed"] - c["over"]) / c["needed"] if c["needed"] else None,
        "fixed_%": 100 * c["fixed"] / c["needed"] if c["needed"] else None,
        "overcorrection_%": 100 * c["over"] / c["clean"] if c["clean"] else None,
        "detect_P_%": 100 * pr, "detect_R_%": 100 * rc,
        "detect_F1_%": 100 * (2 * pr * rc / (pr + rc) if pr + rc else 0.0),
        "exact_match_%": 100 * c["sentence_correct"] / c["sentences"],
        "shortcuts": c["needed"],
    }
    per_family = [{"family": f, "shortcuts": v["needed"], "fixed_%": 100 * v["fixed"] / v["needed"]}
                  for f, v in sorted(fam.items()) if v["needed"]]
    return metrics, per_family, unit_records, sentence_records
