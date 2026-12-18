"""Step A7: S1 dictionary baseline = most common full form for each short form seen in training."""
import csv, json
from collections import Counter, defaultdict

counts = defaultdict(Counter)
for line in open("data/processed/synthetic_train.jsonl", encoding="utf-8"):
    r = json.loads(line)
    for t, n, f in zip(r["tokens"], r["norm"], r["family"]):
        if f:
            counts[t.strip(".,!?").lower()][n.strip(".,!?").lower()] += 1
with open("data/processed/dictionary.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["short", "full", "count"])
    for short, c in sorted(counts.items()):
        full, n = c.most_common(1)[0]
        w.writerow([short, full, n])
print(len(counts), "dictionary entries")
