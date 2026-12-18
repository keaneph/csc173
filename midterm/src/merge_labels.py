"""B9b: merge the two annotators' sheets into the gold file data/interim/labels_final.csv.

Rows marked 'both' come from labels_A (after the third member has resolved the disagreements there);
rows marked 'A' come from labels_A and rows marked 'B' from labels_B.
"""
import sys
import pandas as pd

a = pd.read_csv("outputs/labels_A.csv", dtype=str).fillna("")
b = pd.read_csv("outputs/labels_B.csv", dtype=str).fillna("")
key = ["id", "pos", "token"]
gold = pd.concat([a[a.annotator.isin(["A", "both"])], b[b.annotator == "B"]])
assert len(gold) == len(a) == len(b), f"sheets differ in size: A {len(a)}, B {len(b)}, merged {len(gold)}"
gold["changed"] = gold.changed.str.strip().str.lower()
empty = gold[gold.changed == ""]
if len(empty):
    print(f"{len(empty)} tokens still unlabeled, e.g. message {empty.id.iloc[0]} (annotator {empty.annotator.iloc[0]})")
    sys.exit(1)
missing = gold[(gold.changed == "yes") & (gold.full_form.str.strip() == "")]
if len(missing):
    print(f"{len(missing)} tokens are changed=yes without full_form, e.g. message {missing.id.iloc[0]}")
    sys.exit(1)
gold["pos"] = gold.pos.astype(int)
gold = gold.sort_values(["id", "pos"])
gold.to_csv("data/interim/labels_final.csv", index=False)
print(f"gold labels: {gold.id.nunique()} messages, {len(gold)} tokens, {int((gold.changed == 'yes').sum())} shortcuts -> data/interim/labels_final.csv")
