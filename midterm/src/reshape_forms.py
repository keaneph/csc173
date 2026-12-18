"""B5: Google Form export(s) -> one row per message (data/interim/real_messages_raw.csv).

Reads every data/raw/forms*.csv. Columns are found by their header text, so the exact order
does not matter:
  - consent: header contains "consent" (checkbox with three statements, or Yes/No)
  - province (optional): header contains "province", "grew up" or "where"
  - share (optional): header contains "share"
  - prompts: headers that start with "Scenario <number>"
"""
import glob, os, re
import pandas as pd

EMPTY = {"", "-", "nan", "n/a", "na", "none", "wala", "."}
CONSENT_KEYS = ["18", "real names", "consent"]          # the three checkbox statements

def find(cols, *keys):
    for c in cols:
        if any(k in c.lower() for k in keys):
            return c
    return None

def consent_ok(v):
    v = str(v).lower()
    return v.startswith("yes") or all(k in v for k in CONSENT_KEYS)

rows, people = [], 0
files = sorted(glob.glob("data/raw/forms*.csv"))
assert files, "put the form export in data/raw/ as forms.csv (or forms_A.csv, forms_B.csv)"
for fi, path in enumerate(files):
    df = pd.read_csv(path, dtype=str).fillna("")
    cols = list(df.columns)
    c_consent = find(cols, "consent")
    c_prov = find(cols, "province", "grew up", "where did you")
    c_share = find(cols, "share")
    prompts = [(int(re.match(r"\s*scenario\s*(\d+)", c, re.I).group(1)), c)
               for c in cols if re.match(r"\s*scenario\s*\d+", c, re.I)]
    assert c_consent and prompts, f"{path}: could not find the consent column or 'Scenario N' columns: {cols}"
    ok = df[df[c_consent].apply(consent_ok)]
    print(f"{path}: {len(df)} responses, {len(ok)} with full consent, {len(prompts)} scenario columns")
    for _, r in ok.iterrows():
        people += 1
        pid = f"P{people:02d}"
        for no, col in prompts:
            rows.append({"participant": pid, "prompt_no": no, "prompt": col,
                         "province": r[c_prov].strip() if c_prov else "",
                         "share_ok": (r[c_share].strip().lower().startswith("yes")) if c_share else False,
                         "text": str(r[col]).strip()})
out = pd.DataFrame(rows)
out["text"] = (out.text.str.replace(r"(\+?63|0)9\d{9}", "[NUM]", regex=True)
                       .str.replace(r"\s+", " ", regex=True).str.strip())
out = out[~out.text.str.lower().isin(EMPTY)]
os.makedirs("data/interim", exist_ok=True)
out.to_csv("data/interim/real_messages_raw.csv", index=False)
print(f"\n{len(out)} messages from {out.participant.nunique()} participants -> data/interim/real_messages_raw.csv")
