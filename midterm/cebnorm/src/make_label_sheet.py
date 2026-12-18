"""B7: one row per token -> outputs/label_sheet.csv, with each message assigned to annotator A, B or both.

OVERLAP messages are labeled by both annotators (for Cohen's kappa); the rest are split between A and B.
Columns A-H are the same as in the plan (D changed, E full_form, F family, G ambiguous, H note);
column I says who labels the message.
"""
import random
import pandas as pd

OVERLAP = 30
msgs = pd.read_csv("data/interim/real_messages.csv", dtype=str).fillna("")
assert {"id", "text"} <= set(msgs.columns), "real_messages.csv needs columns id and text"
assert msgs.id.is_unique, "duplicate ids in real_messages.csv"
ids = list(msgs.id)
random.seed(7); random.shuffle(ids)
overlap = set(ids[:OVERLAP])
who = {m: "both" for m in overlap}
for i, m in enumerate(ids[OVERLAP:]):
    who[m] = "A" if i % 2 == 0 else "B"

rows = []
for _, m in msgs.iterrows():
    for i, tok in enumerate(str(m.text).split()):
        rows.append({"id": m.id, "pos": i, "token": tok, "changed": "", "full_form": "",
                     "family": "", "ambiguous": "", "note": "", "annotator": who[m.id]})
sheet = pd.DataFrame(rows)
order = {"both": 0, "A": 1, "B": 2}
sheet = sheet.sort_values(by=["annotator", "id", "pos"], key=lambda s: s.map(order) if s.name == "annotator" else s)
sheet.to_csv("outputs/label_sheet.csv", index=False)
open("outputs/ids_overlap.txt", "w").write("\n".join(sorted(overlap)))
n = pd.Series(who).value_counts().to_dict()
print(f"{len(msgs)} messages, {len(sheet)} tokens -> outputs/label_sheet.csv")
print(f"messages per annotator: both {n.get('both', 0)}, A only {n.get('A', 0)}, B only {n.get('B', 0)}")
print(f"tokens to label: A {int((sheet.annotator != 'B').sum())}, B {int((sheet.annotator != 'A').sum())}")
