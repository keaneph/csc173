"""Step A5b: how many rules actually fire on the clean sentences -> outputs/coverage.csv."""
import csv, re
from collections import Counter, defaultdict

text = " " + " ".join(r["text"].lower() for r in csv.DictReader(
    open("data/interim/clean_sentences.csv", encoding="utf-8"))) + " "
text = re.sub(r"[^a-z0-9'\- ]", " ", text)
text = re.sub(r"\s+", " ", text)
words = Counter(text.split())
rows = list(csv.DictReader(open("rules/rules.csv", encoding="utf-8")))
firing = defaultdict(int)
with open("outputs/coverage.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["full", "short", "family", "hits", "status"])
    for r in rows:
        full = r["full"].strip().lower()
        hits = text.count(f" {full} ") if " " in full else words[full]
        status = "ok" if hits >= 5 else "low"
        if status == "ok":
            firing[r["family"]] += 1
        w.writerow([full, r["short"], r["family"], hits, status])
for fam in ["F1", "F2", "F3", "F5", "F6", "F7", "F8"]:
    flag = "" if firing[fam] >= 10 else "  <-- needs more rows that fire"
    print(f"{fam}: {firing[fam]} rows with 5+ hits{flag}")
