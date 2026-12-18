"""Step A5: keep clean, Cebuano, sentence-sized lines -> data/interim/clean_sentences.csv."""
import re
import pandas as pd

CEB = set("""ang sa ug og nga na ko ka man kay mga si ni ra pa ba lang dili wala naa kini kana
ako ikaw siya ta mi mo sila nato nako nimo niya unsa asa kinsa jud gyud pud sad diay kaayo
karon unya ugma gahapon kagahapon ganiha didto diri diha ani ana adto muadto moadto mao
basin tingali siguro gani lagi bitaw unta kung para tungod apan pero niadtong aron""".split())
SURI = {"ija", "sija", "nija", "gajod", "jari", "karajaw", "jaon"}   # Surigaonon markers

def words(t):
    return re.findall(r"[a-z']+", t.lower())

df = pd.read_csv("data/interim/all_sentences.csv")
df["text"] = (df.text.astype(str).str.replace("­", "", regex=False)
              .str.replace(r"\s+", " ", regex=True).str.strip())
df = df[df.text.str.split().str.len().between(4, 25)]
df = df[df.text.str.len() < 200]
df = df[~df.text.str.contains(r"http|www|@|#", case=False, regex=True)]
df = df[df.text.str.upper() != df.text]
df = df[~df.text.str.contains(r"\d{4,}", regex=True)]
df = df[~df.text.str.contains(r"\b[A-Z][a-z]{1,4}\.$", regex=True)]
df = df[df.text.apply(lambda t: any(w in CEB for w in words(t)))]
df = df[~df.text.apply(lambda t: any(w in SURI for w in words(t)))]
df["key"] = df.text.str.lower().str.replace(r"[^a-z ]", "", regex=True)
df = df.drop_duplicates("key").drop(columns="key")
print(df.source.value_counts().to_string())
print("TOTAL:", len(df))
df.to_csv("data/interim/clean_sentences.csv", index=False)
