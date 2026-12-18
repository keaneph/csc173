"""Step A6: generator v3 -> synthetic train/dev/test files in data/processed/.

v3 changes (after spot-check 1 failed with 44/100 bad):
- no automatic vowel dropping (F1) and no automatic s->z/x (F8): only team rules in rules.csv shorten words
- stretched vowels (F4) only on a short list of expressive words
- unchanged pairs are now an exact share (25%; 10% for held-out F8). Before, sentences with no rule
  word were skipped only on the "shorten" branch, which pushed the unchanged share up to 37%.
"""
import csv, json, random, re
from collections import defaultdict, Counter

random.seed(42)
VOWELS = set("aeiou")
SPLIT_PUNCT = re.compile(r"^(\W*)(.*?)(\W*)$")
TRAIN_F = {"F1", "F2", "F3", "F4", "F5", "F6"}
F4_WORDS = {"kaayo", "lami", "grabe", "sige", "oo", "hala", "lagi", "gwapa", "gwapo", "ayo"}
P_WORD = 0.2            # chance each eligible word is shortened
UNCHANGED_SHARE = 0.25  # exactly 25% of train/dev/familiar-test pairs are left unchanged

LEX, BIGRAM = defaultdict(list), defaultdict(list)
for r in csv.DictReader(open("rules/rules.csv", encoding="utf-8")):
    full, short, fam = r["full"].strip().lower(), r["short"].strip().lower(), r["family"].strip().upper()
    (BIGRAM if " " in full else LEX)[full].append((short, fam))

def f4(w):   # stretched last vowel, expressive words only
    if w not in F4_WORDS or w[-1] not in VOWELS:
        return None
    return w + w[-1] * random.randint(2, 3)

def f7(w):   # reduplication -> word2
    m = re.fullmatch(r"([a-z]{2,})-\1", w)
    return m.group(1) + "2" if m else None

def options(core, fams, allow_f4):
    lex = [(s, f) for s, f in LEX.get(core, []) if f in fams]
    auto = []
    if "F7" in fams and (s := f7(core)):
        auto.append((s, "F7"))
    if allow_f4 and "F4" in fams and (s := f4(core)):
        auto.append((s, "F4"))
    return lex, auto

def shorten(sentence, fams, p):
    raw = sentence.split()
    toks, norms, fl, i = [], [], [], 0
    f4_left = True                             # at most one stretched word per sentence
    while i < len(raw):
        word = raw[i].lower()
        pre, core, post = SPLIT_PUNCT.match(word).groups()
        is_name = i > 0 and raw[i][:1].isupper()   # never shorten names
        if not is_name and i + 1 < len(raw) and not post and not raw[i + 1][:1].isupper():
            pre2, core2, post2 = SPLIT_PUNCT.match(raw[i + 1].lower()).groups()
            bopts = [(s, f) for s, f in BIGRAM.get(f"{core} {core2}", []) if f in fams]
            if bopts and not pre2 and random.random() < p:
                s, f = random.choice(bopts)
                toks.append(pre + s + post2); norms.append(f"{pre}{core} {core2}{post2}"); fl.append(f)
                i += 2
                continue
        chosen = None
        if not is_name and random.random() < p:
            lex, auto = options(core, fams, f4_left)
            if lex and (not auto or random.random() < 0.8):
                chosen = random.choice(lex)
            elif auto:
                chosen = random.choice(auto)
        if chosen:
            s, f = chosen
            if f == "F4":
                f4_left = False
            toks.append(pre + s + post); fl.append(f)
        else:
            toks.append(word); fl.append(None)
        norms.append(word)
        i += 1
    return toks, norms, fl

def eligible(sentence, fams):
    ws = [SPLIT_PUNCT.match(w.lower()).group(2) for w in sentence.split()]
    if any(options(w, fams, False)[0] or options(w, fams, False)[1] for w in ws):
        return True
    return any(f in fams for a, b in zip(ws, ws[1:]) for _, f in BIGRAM.get(f"{a} {b}", []))

def build(pool, fams, n, unchanged_share, prefix, p=P_WORD, single_pass=False):
    """Make n pairs: exactly round(n * unchanged_share) unchanged, the rest with 1+ shortcut."""
    n_unch = round(n * unchanged_share)
    n_short = n - n_unch
    examples, k = [], 0
    limit = len(pool) if single_pass else n_short * 20
    while len(examples) < n_short and k < limit:
        sent = pool[k % len(pool)]; k += 1
        for _ in range(8):
            t, nm, fl = shorten(sent, fams, p)
            if any(fl):
                examples.append((t, nm, fl)); break
    start = random.randrange(len(pool))
    for j in range(n_unch):
        w = pool[(start + j) % len(pool)].lower().split()
        examples.append((w, w, [None] * len(w)))
    random.shuffle(examples)
    return [{"id": f"{prefix}-{i:06d}", "original": " ".join(t), "normalized": " ".join(nm),
             "tokens": t, "norm": nm, "family": fl} for i, (t, nm, fl) in enumerate(examples)]

def save(rows, path):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    fams = Counter(f for r in rows for f in r["family"] if f)
    unchanged = sum(1 for r in rows if r["original"] == r["normalized"])
    print(f"{path}: {len(rows)} examples, {unchanged} unchanged ({100*unchanged/max(len(rows),1):.0f}%), "
          f"families {dict(sorted(fams.items()))}")

if __name__ == "__main__":
    sents = [r["text"] for r in csv.DictReader(open("data/interim/clean_sentences.csv", encoding="utf-8"))]
    random.shuffle(sents)
    f7_pool = [s for s in sents if eligible(s, {"F7"})][:600]
    f7_set = set(f7_pool)
    rest = [s for s in sents if s not in f7_set]
    f8_pool, test_pool, dev_pool, train_pool = rest[:1000], rest[1000:2000], rest[2000:3000], rest[3000:]

    save(build(train_pool, TRAIN_F, 20000, UNCHANGED_SHARE, "train"), "data/processed/synthetic_train.jsonl")
    save(build(dev_pool, TRAIN_F, 1000, UNCHANGED_SHARE, "dev"), "data/processed/synthetic_dev.jsonl")
    save(build(test_pool, TRAIN_F, 1000, UNCHANGED_SHARE, "famtest"), "data/processed/synthetic_test_familiar.jsonl")
    save(build(f7_pool, {"F7"}, len(f7_pool), 0.0, "heldF7", p=0.9, single_pass=True),
         "data/processed/synthetic_test_heldout_f7.jsonl")
    save(build(f8_pool, {"F8"}, 1000, 0.10, "heldF8", p=0.25), "data/processed/synthetic_test_heldout_f8.jsonl")
