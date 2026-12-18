"""B11: the numbers about the real data that go in the paper (reads dev + test together; no model involved)."""
import json
from collections import Counter
import pandas as pd

rows = []
for name in ("real_dev", "real_test"):
    for l in open(f"data/processed/{name}.jsonl", encoding="utf-8"):
        r = json.loads(l); r["split"] = name; rows.append(r)
msgs = pd.read_csv("data/interim/real_messages.csv", dtype=str).fillna("")

tokens = sum(len(r["tokens"]) for r in rows)
changed = sum(1 for r in rows for f in r["family"] if f)
fam = Counter(f for r in rows for f in r["family"] if f)
amb = sum(sum(r["ambiguous"]) for r in rows)
print(f"messages: {len(rows)} (dev {sum(r['split']=='real_dev' for r in rows)}, test {sum(r['split']=='real_test' for r in rows)})")
print(f"participants: {msgs.participant.nunique() if 'participant' in msgs.columns else '?'}; provinces: {sorted(set(msgs.province)) if 'province' in msgs.columns else '?'}")
print(f"tokens: {tokens}; shortcut tokens: {changed} ({100*changed/tokens:.1f}% of tokens; {changed/len(rows):.2f} per message)")
print("per family:", dict(sorted(fam.items())))
print(f"ambiguous tokens: {amb}")
print(f"messages with share_ok: {sum(r['share_ok'] for r in rows)} of {len(rows)}")
# shortcut forms in the real data that never appear as shortcuts in synthetic training (natural RQ3 set)
train_short = set()
for l in open("data/processed/synthetic_train.jsonl", encoding="utf-8"):
    r = json.loads(l)
    train_short |= {t.strip(".,!?").lower() for t, f in zip(r["tokens"], r["family"]) if f}
real_short = Counter(t.strip(".,!?").lower() for r in rows for t, f in zip(r["tokens"], r["family"]) if f)
unseen = {s: n for s, n in real_short.items() if s not in train_short}
print(f"distinct real shortcut forms: {len(real_short)}; never seen in training: {len(unseen)} forms, {sum(unseen.values())} tokens")
print("most common unseen:", sorted(unseen.items(), key=lambda x: -x[1])[:15])
