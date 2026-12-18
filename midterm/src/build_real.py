"""B10: gold labels -> data/processed/real_dev.jsonl (40) and real_test.jsonl (160, LOCKED).

Input: data/interim/labels_final.csv (the adjudicated labels_A sheet) and data/interim/real_messages.csv.
"""
import hashlib, json, os, random, re, sys
import pandas as pd

N_DEV_MAX = 40          # dev = 20% of the messages, at most 40; the rest is the locked test set
lab = pd.read_csv("data/interim/labels_final.csv", dtype=str).fillna("")
lab = lab[lab.id != ""]
lab["pos"] = lab.pos.astype(int)
lab["changed"] = lab.changed.str.strip().str.lower()
meta = pd.read_csv("data/interim/real_messages.csv", dtype=str).fillna("").set_index("id")

unlabeled = lab[lab.changed == ""]
if len(unlabeled):
    sys.exit(f"{len(unlabeled)} tokens still have an empty 'changed' cell (e.g. message {unlabeled.id.iloc[0]}). Finish labeling first.")
bad = lab[(lab.changed == "yes") & (lab.full_form.str.strip() == "")]
if len(bad):
    sys.exit(f"{len(bad)} tokens are changed=yes but have no full_form (e.g. message {bad.id.iloc[0]}).")

records = []
for mid, g in lab.groupby("id", sort=False):
    g = g.sort_values("pos")
    toks = g.token.astype(str).str.lower().tolist()
    def with_punct(tok, full):
        """Annotators may drop punctuation: 'nmn,' -> 'naman' becomes 'naman,'."""
        full = full.strip().lower()
        lead = re.match(r"^\W*", tok).group(0); trail = re.search(r"\W*$", tok).group(0)
        core = full.strip(".,!?;:\"'()")
        return lead + core + trail
    norm = [with_punct(t, f) if c == "yes" else t for t, c, f in zip(toks, g.changed, g.full_form)]
    records.append({"id": mid, "source": "elicited",
                    "variety": meta.loc[mid, "province"] if "province" in meta.columns else "",
                    "share_ok": str(meta.loc[mid].get("share_ok", "")).lower() == "true",
                    "pilot": str(meta.loc[mid].get("pilot", "")).lower() == "yes",
                    "original": " ".join(toks), "normalized": " ".join(norm), "tokens": toks, "norm": norm,
                    "family": [f.strip() if c == "yes" else None for c, f in zip(g.changed, g.family)],
                    "ambiguous": (g.ambiguous.str.strip().str.lower() == "yes").tolist()})

N_DEV = min(N_DEV_MAX, round(0.2 * len(records)))
pilot = [r for r in records if r["pilot"]]
rest = [r for r in records if not r["pilot"]]
random.seed(42); random.shuffle(rest)
dev = pilot + rest[: max(0, N_DEV - len(pilot))]
test = rest[max(0, N_DEV - len(pilot)):]
os.makedirs("data/processed", exist_ok=True)
for name, rows in (("real_dev", dev), ("real_test", test)):
    path = f"data/processed/{name}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)} messages, sha256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()}")
print("Now: copy real_test.jsonl to data/processed_LOCKED/, paste both sha256 values into outputs/experiment_log.md, and do not open the test file until the final evaluation.")
