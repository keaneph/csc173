# Experiment log — Cebuano shortcut normalization

Clean rewrite on 2026-11-11 from the files in Drive. The old, repetitive log is kept as
`experiment_log_OLD_messy.md`. Every entry below is a fact that can be checked against a file.
New entries get appended at the bottom by the notebook.

## 2026-11-08 — Rules, sentences, sources, generator v1 and v2

- Rules: AI-drafted candidate list (~330 rows) reviewed by the team; real-word short forms removed
  (tara→ta, asa ka→saka, …), digit forms moved to F7, clipping forms moved to F2. Frozen as
  `rules_FROZEN_v1.csv`, 287 rows.
- Team sentences: 423 lines in `data/raw/team_sentences.txt` (team-written plus ~130 AI-drafted
  lines, all reviewed; shortcuts that slipped in were corrected).
- Sources loaded: CebuaNER 8,079 sentences (articles split into sentences, ALL-CAPS headlines
  removed), PhCodeSwitch 5,138 (`data/transcripts.txt`), team 423.
- Filter v1: 7,830 clean sentences (CebuaNER 3,784 · PhCodeSwitch 3,625 · team 421).
- Coverage (rows with 5+ hits): F1 58 · F2 31 · F3 12 · F5 38 · F6 16 · F7 13 · F8 53.
- Generator v1 REJECTED: automatic vowel-drop and stretch rules dominated; unrealistic forms
  (knhnglng, cln wtr), shortened names; only 25 F7 test cases.
- Generator v2: lexicon preferred 80%, auto F1 only on 4–7 letter words, F4 once per sentence in
  15% of sentences, names never shortened, auto F8 = s→z/x only, separate held-out F7 and F8 tests.
  Output: train 20,000 (5,195 unchanged; F1 20,484 · F2 544 · F3 898 · F4 1,905 · F5 101 · F6 111),
  dev 1,000, familiar test 1,000, held-out F7 399, held-out F8 1,000. Leak check: only `4` and `2`.

## 2026-11-10 — Spot-check 1 fails, generator v3, spot-check 2 passes

- Spot-check 1 (100 v2 training pairs, two raters): 56 ok · 33 unrealistic · 11 wrong → FAILED
  (limit 10 bad). Causes: all 14 rows with a stretched vowel were bad (stretching hit function
  words: saaaa, ngaaaa, kaaa); 29 bad rows were automatic vowel drops on words nobody shortens
  (sba, tbg, plbt, pyg); a few wrong rows came from the base sentences (typo, Surigaonon, ug/og).
  File: `outputs/spotcheck1_rated.tsv`.
- Generator v3: automatic F1 and automatic F8 removed (only team rules shorten words); F4 only on
  an expressive-word list (kaayo, lami, grabe, sige, oo, hala, lagi, gwapa, gwapo, ayo), at most
  once per sentence.
- Filter v2: Surigaonon marker words (ija, sija, nija, gajod, jari, karajaw, jaon) removed →
  7,770 clean sentences (CebuaNER 3,784 · PhCodeSwitch 3,565 · team 421).
- Generator v3, first run: train 20,000 but 7,328 unchanged (37%) because sentences with no rule
  word were skipped only on the "shorten" branch. Families: F1 8,913 · F2 1,695 · F3 2,842 ·
  F4 173 · F5 289 · F6 206.
- Spot-check 2 (100 pairs from the v3 first run, new sample seed 8): 93 ok · 3 unrealistic ·
  2 wrong · 2 unsure → PASSED (≤7 bad). Notes for the paper: raters stretch kaayo as kaaayooo;
  two "wrong" rows were shortcuts already present in the base sentences (wa, sud); a few
  Surigaonon spellings (ajaw, jaoy, bayay) still pass the filter. File: `outputs/spotcheck2_rated.tsv`.
  This result carries over to the final data: the shortening code did not change afterwards and
  unchanged pairs are never in the spot-check sample.
- Dictionary baseline (old notebook scorer): 47.3% sentence accuracy on v2 dev; 95.4% on v3 dev.

### ByT5 pilot runs (teammate, old notebook; NOT the reported runs)

All three: google/byt5-small, lr 1e-4, Adafactor, batch 1 × accumulation 16, gradient
checkpointing, bf16 flag set on a Tesla T4, greedy decoding, seed 42, transformers 4.57.1.

- `byt5-small_20261110_055509` — trained on the **v2 data (rejected by spot-check 1)**,
  3 epochs = 3,750 steps, finished. Dev (v2) ERR 0.561 → 0.651 → 0.677 by epoch; detection F1
  97.4; overcorrection 0.25%; exact match 69.5%; training loss 1.98 → 0.029. Checkpoints 2500 and
  3750 are in Drive (model weights need checking, see README). Useful only as evidence that the
  training setup learns; not comparable to the final data.
- `byt5-small_20261110_175137` — started on the same v2 data; no checkpoint found.
- `byt5-small_20261110_190751` — started on the v3 first-run data (37% unchanged); no checkpoint found.

## 2026-11-11 — Clean-up and final data (this package)

- Found why CebuaNER loaded as 16,158: Drive held two copies (`cebuaner_final_annotated.txt` and
  `…(1).txt`) and the loader globbed `*.txt`. Deduplication hid it (7,770 clean either way).
  Loader now reads the one file. Verified: the rebuilt `clean_sentences.csv` is byte-identical
  (sha256 c1393601…) to the one in Drive.
- Rules: the team's `rules.csv` had 287 rows = 271 unique + 16 accidental duplicates (all F8 -h
  forms); 15 rows had been removed by the team since v1 (dyon, gni, gd, kni, knang, kning, mkita,
  mngita, mglaag, mgpuyo, nktulog, pagcge, litra2, too→2, eow). Deduplicated → `rules_FROZEN_v2.csv`,
  **271 rows** (F1 62 · F2 33 · F3 12 · F5 73 · F6 23 · F7 30 · F8 38). Coverage unchanged except
  F8 53 → 37 (duplicates had been counted twice). F8 is held out, so training data is unaffected.
- Generator v3 final: exact unchanged share (25% train/dev/familiar; 10% held-out F8).
  **Final data (seed 42, reproducible):**
  - train 20,000 (5,000 unchanged): F1 10,597 · F2 2,048 · F3 3,355 · F4 203 · F5 354 · F6 248
  - dev 1,000 (250 unchanged): F1 541 · F2 110 · F3 165 · F4 8 · F5 15 · F6 7
  - familiar test 1,000 (250 unchanged): F1 552 · F2 88 · F3 173 · F4 10 · F5 16 · F6 18
  - held-out F7 395 (408 shortcuts) · held-out F8 1,000 (100 unchanged, 987 shortcuts)
  - sha256: train adeb853e… · dev 273bcd01… · familiar ceb87974… · F7 ef57edb8… · F8 acc395e6…
- Leak check: 108 held-out short forms; only `4` (48) and `2` (42) appear in training, as numerals.
- Dictionary (S1): 195 entries. Baselines with the shared scorer (`src/eval_utils.py`):

  | set | system | ERR | fixed % | overcorrection % | exact match % |
  |---|---|---|---|---|---|
  | dev | S0 no change | 0.000 | 0.0 | 0.00 | 25.0 |
  | dev | S1 dictionary | 0.940 | 97.6 | 0.24 | 95.0 |
  | familiar test | S1 dictionary | 0.947 | 97.9 | 0.20 | 95.7 |
  | held-out F7 | S1 dictionary | −0.061 | 0.0 | 0.49 | 0.0 |
  | held-out F8 | S1 dictionary | −0.052 | 0.0 | 0.38 | 9.8 |

  (S1 is near-perfect on familiar synthetic data by construction; it scores below zero on the
  held-out families, as RQ3 predicts.)
- Data frozen as `data/processed_FROZEN_v3/`.

## Next entries (appended by the notebook)

### 2026-11-11 — Part 1 rerun (notebook)
- train: 20000 pairs, 5000 unchanged, families {'F1': 10548, 'F2': 1982, 'F3': 3356, 'F4': 202, 'F5': 359, 'F6': 285}
- dev: 1000 pairs, 250 unchanged, families {'F1': 547, 'F2': 82, 'F3': 166, 'F4': 9, 'F5': 16, 'F6': 24}
- test_familiar: 1000 pairs, 250 unchanged, families {'F1': 548, 'F2': 100, 'F3': 152, 'F4': 9, 'F5': 18, 'F6': 12}
- test_heldout_f7: 396 pairs, 0 unchanged, families {'F7': 411}
- test_heldout_f8: 1000 pairs, 100 unchanged, families {'F8': 987}
- spot-check 2 (recorded): {'ok': 93, 'unrealistic': 3, 'wrong': 2, 'idk': 2}
- reproduction check: DIFFERS: data/interim/clean_sentences.csv, data/processed/synthetic_train.jsonl, data/processed/synthetic_dev.jsonl, data/processed/synthetic_test_familiar.jsonl, data/processed/synthetic_test_heldout_f7.jsonl, data/processed/synthetic_test_heldout_f8.jsonl, data/processed/dictionary.csv


### 2026-11-11 08:37 — outputs/runs/smoke_seed42 dev results (smoke=True)
       system     ERR  fixed_%  overcorrection_%  detect_P_%  detect_R_%  detect_F1_%  exact_match_%  shortcuts
 S0 no change   0.000    0.000             0.000       0.000         0.0        0.000           24.5        163
S1 dictionary   0.933   96.933             0.247      96.450       100.0       98.193           94.5        163
      S2 ByT5 -14.104    3.067            94.737       6.607       100.0       12.395            1.5        163

system  S0 no change  S1 dictionary  S2 ByT5
family                                      
F1               0.0          100.0      2.8
F2               0.0           73.7      0.0
F3               0.0          100.0      3.7
F4               0.0          100.0     25.0
F5               0.0          100.0      0.0
F6               0.0          100.0      0.0

### 2026-11-11 15:01 — real data v1.0 (test LOCKED)
- real_dev.jsonl sha256 e493b4c638a6ed9f447e0217e2ba1f4437774ae43f55d399c8b4b1f2b6fb6402
- real_test.jsonl sha256 a9bc1a6b3fb9bb3bc99831178133657944bac054bf70d208e4871fcd58248b6d

### 2026-11-11 15:13 — real data v1.0 (test LOCKED)
- real_dev.jsonl sha256 e493b4c638a6ed9f447e0217e2ba1f4437774ae43f55d399c8b4b1f2b6fb6402
- real_test.jsonl sha256 a9bc1a6b3fb9bb3bc99831178133657944bac054bf70d208e4871fcd58248b6d

### 2026-11-11 15:15 — real data v1.0 (test LOCKED)
- real_dev.jsonl sha256 baad34f355ef4aaa86f6ddb498450cd11cc5932eaba3dd0b9373ba6806248f08
- real_test.jsonl sha256 d0cc7f1ebf4c135de7d549ea50f8befcc8d2a404ec7853b6c1411eaea29d3779


### 2026-11-11 18:09 — outputs/runs/s2_seed42 dev results (smoke=False)
       system   ERR  fixed_%  overcorrection_%  detect_P_%  detect_R_%  detect_F1_%  exact_match_%  shortcuts
 S0 no change 0.000    0.000             0.000       0.000       0.000        0.000           25.0        844
S1 dictionary 0.949   97.393             0.164      97.561      99.526       98.534           95.7        844
      S2 ByT5 0.945   96.564             0.132      97.986      97.986       97.986           95.4        844

system  S0 no change  S1 dictionary  S2 ByT5
family                                      
F1               0.0          100.0     99.1
F2               0.0           78.0     82.9
F3               0.0          100.0     99.4
F4               0.0          100.0    100.0
F5               0.0           75.0     50.0
F6               0.0          100.0     95.8


### 2026-11-11 18:14 — outputs/runs/s2_seed42 dev results (smoke=False)
       system   ERR  fixed_%  overcorrection_%  detect_P_%  detect_R_%  detect_F1_%  exact_match_%  shortcuts
 S0 no change 0.000    0.000             0.000       0.000       0.000        0.000           25.0        844
S1 dictionary 0.949   97.393             0.164      97.561      99.526       98.534           95.7        844
      S2 ByT5 0.945   96.564             0.132      97.986      97.986       97.986           95.4        844

system  S0 no change  S1 dictionary  S2 ByT5
family                                      
F1               0.0          100.0     99.1
F2               0.0           78.0     82.9
F3               0.0          100.0     99.4
F4               0.0          100.0    100.0
F5               0.0           75.0     50.0
F6               0.0          100.0     95.8


### 2026-11-11 18:25 — outputs/runs/s2_seed42 synthetic test results
           test        system    ERR  fixed_%  overcorrection_%  detect_P_%  detect_R_%  detect_F1_%  exact_match_%  shortcuts
  test_familiar  S0 no change  0.000    0.000             0.000       0.000       0.000        0.000           25.0        839
  test_familiar S1 dictionary  0.918   97.616             0.378      94.463      99.642       96.984           93.5        839
  test_familiar       S2 ByT5  0.933   97.616             0.278      95.829      98.570       97.180           94.5        839
test_heldout_f7  S0 no change  0.000    0.000             0.000       0.000       0.000        0.000            0.0        411
test_heldout_f7 S1 dictionary -0.061    0.000             0.490       0.000       0.000        0.000            0.0        411
test_heldout_f7       S2 ByT5 -0.061    0.000             0.490       7.407       0.487        0.913            0.0        411
test_heldout_f8  S0 no change  0.000    0.000             0.000       0.000       0.000        0.000           10.0        987
test_heldout_f8 S1 dictionary -0.033    0.000             0.250       0.000       0.000        0.000            9.8        987
test_heldout_f8       S2 ByT5 -0.041    0.304             0.325      78.173      15.603       26.014           10.0        987

### 2026-11-11 18:41 — FINAL evaluation on real test (n=160, sha256 d0cc7f1ebf4c135d…)
                system   ERR  ERR_CI_low  ERR_CI_high  fixed_%  overcorrection_%  detect_F1_%  exact_match_%
          S0 no change 0.000       0.000        0.000    0.000             0.000        0.000         36.875
         S1 dictionary 0.366       0.286        0.446   36.552             0.000       54.271         57.500
               S2 ByT5 0.255       0.187        0.324   26.897             0.311       61.972         48.750
S2-nc ByT5, no context 0.193       0.101        0.285   27.586             1.866       66.949         48.125
    S4 ByT5 + real dev 0.386       0.273        0.492   48.966             2.333       74.510         57.500

paired differences: {"S2 \u2212 S1 (RQ1)": "-0.112 [-0.180, -0.050]", "S2 \u2212 S2-nc (RQ2, context)": "+0.060 [-0.024, +0.152]", "S4 \u2212 S2 (RQ5, real dev)": "+0.132 [+0.029, +0.235]"}

system               S0 no change  S1 dictionary  S2 ByT5  S2-nc ByT5, no context  S4 ByT5 + real dev
F1 (n=27)                     0.0           44.4     51.9                    44.4                55.6
F2 (n=52)                     0.0           57.7     34.6                    36.5                67.3
F3 (n=9)                      0.0            0.0     11.1                    22.2                22.2
F4 (n=23)                     0.0            4.3      4.3                     4.3                52.2
F5 (n=19)                     0.0           47.4     26.3                    31.6                31.6
F6 (n=13)                     0.0            7.7      0.0                     0.0                 7.7
F7 (n=1)                      0.0            0.0      0.0                     0.0                 0.0
typo (n=1)                    0.0            0.0      0.0                     0.0                 0.0
ambiguous (n=7)               0.0            0.0     14.3                     0.0                14.3
unseen forms (n=91)           0.0            0.0      3.3                     4.4                25.3
seen forms (n=54)             0.0           98.1     66.7                    66.7                88.9

### LLM baseline (Qwen/Qwen2.5-7B-Instruct, 4-bit, greedy, 5-shot from dev) run once on real test sha256 d0cc7f1ebf4c135d
             system    ERR          ERR_CI  fixed_%  overcorrection_%  detect_F1_%  exact_match_%
      S1 dictionary  0.366  [0.286, 0.446]   36.552             0.000       54.271          57.50
            S2 ByT5  0.255  [0.187, 0.324]   26.897             0.311       61.972          48.75
  S4 ByT5 + 40 real  0.386  [0.273, 0.492]   48.966             2.333       74.510          57.50
S5 LLM (Qwen2.5-7B) -0.055 [-0.180, 0.057]   18.621             5.443       46.154          35.00
{"LLM \u2212 S1": "-0.424 [-0.567, -0.288]", "LLM \u2212 S2": "-0.311 [-0.448, -0.188]", "LLM \u2212 S4": "-0.443 [-0.604, -0.283]"}
