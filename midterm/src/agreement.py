"""B8/B9: inter-annotator agreement.  python src/agreement.py labels_A.csv labels_B.csv [ids.txt]

Compares only the messages that BOTH annotators labeled (optionally restricted to the ids in ids.txt).
Prints Cohen's kappa on the changed yes/no decision, full-form agreement on tokens both marked
changed, and writes outputs/disagreements.csv for adjudication.
"""
import sys
import pandas as pd
from sklearn.metrics import cohen_kappa_score

a = pd.read_csv(sys.argv[1], dtype=str).fillna("")
b = pd.read_csv(sys.argv[2], dtype=str).fillna("")
for df in (a, b):
    df["changed"] = df["changed"].str.strip().str.lower()
    df["full_form"] = df["full_form"].str.strip().str.lower().str.strip(".,!?;:\"'()")   # ignore punctuation
    df["pos"] = df["pos"].astype(int)
if len(sys.argv) > 3:
    keep = {l.strip() for l in open(sys.argv[3]) if l.strip()}
    a, b = a[a.id.isin(keep)], b[b.id.isin(keep)]

# only messages both annotators actually filled in
done_a = set(a[a.changed != ""].id); done_b = set(b[b.changed != ""].id)
both_ids = done_a & done_b
a, b = a[a.id.isin(both_ids)], b[b.id.isin(both_ids)]
m = a.merge(b, on=["id", "pos", "token"], suffixes=("_a", "_b"))
m = m[(m.changed_a != "") & (m.changed_b != "")]
print(f"messages labeled by both: {len(both_ids)} | tokens compared: {len(m)}")
if len(m) == 0:
    sys.exit("nothing to compare: make sure both sheets have 'yes'/'no' in the changed column")

kappa = cohen_kappa_score(m.changed_a, m.changed_b)
agree = (m.changed_a == m.changed_b).mean()
print(f"changed yes/no: raw agreement {100*agree:.1f}% | Cohen's kappa {kappa:.3f}  ({'PASS' if kappa >= 0.70 else 'below 0.70: adjudicate and relabel'})")
both = m[(m.changed_a == "yes") & (m.changed_b == "yes")]
if len(both):
    print(f"full-form agreement on {len(both)} tokens both marked changed: {100*(both.full_form_a == both.full_form_b).mean():.1f}%")
dis = m[(m.changed_a != m.changed_b) | ((m.changed_a == "yes") & (m.full_form_a != m.full_form_b))]
dis.to_csv("outputs/disagreements.csv", index=False)
print(f"{len(dis)} disagreements -> outputs/disagreements.csv")
