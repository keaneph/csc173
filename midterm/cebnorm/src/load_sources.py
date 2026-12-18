"""Step A3: load the three base-text sources into data/interim/all_sentences.csv."""
import csv, os, re

CEBUANER = "data/raw/cebuaner/cebuaner_final_annotated.txt"   # only this file (globbing *.txt loaded it twice)
PHCODESWITCH = "data/raw/phcodeswitch/data/transcripts.txt"
TEAM = "data/raw/team_sentences.txt"

def read_conll(path):
    """CebuaNER: one word per line, blank line between articles. Drops the ALL-CAPS headline."""
    docs, cur = [], []
    def flush():
        while cur and (cur[0].isupper() or cur[0] in ",.:;-"):
            cur.pop(0)
        if cur:
            docs.append(" ".join(cur))
        cur.clear()
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("-DOCSTART-"):
            flush(); continue
        cur.append(line.split()[0])
    flush()
    return [re.sub(r" ([,.!?;:])", r"\1", d) for d in docs]

def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]

ID = re.compile(r"^[A-Za-z]*\d+[_\-]\d+$")
def read_transcripts(path):
    """PhCodeSwitch: lines like 'S001_0001|text'."""
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        if "\t" in line:
            text = line.split("\t")[-1]
        elif "|" in line:
            text = line.split("|", 1)[1]
        else:
            parts = line.split(maxsplit=1)
            text = parts[1] if len(parts) == 2 and ID.match(parts[0]) else line
        out.append(text.strip())
    return out

if __name__ == "__main__":
    all_sents = []
    for doc in read_conll(CEBUANER):
        all_sents += [("cebuaner", s) for s in split_sentences(doc)]
    all_sents += [("phcodeswitch", s) for s in read_transcripts(PHCODESWITCH)]
    if os.path.exists(TEAM):
        all_sents += [("team", l.strip()) for l in open(TEAM, encoding="utf-8") if l.strip()]
    os.makedirs("data/interim", exist_ok=True)
    with open("data/interim/all_sentences.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["source", "text"]); w.writerows(all_sents)
    print({src: sum(1 for s, _ in all_sents if s == src) for src in ("cebuaner", "phcodeswitch", "team")})
