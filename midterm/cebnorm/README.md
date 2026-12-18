# Cebuano Shortcut Normalization: Restoring Texting Shortcuts to Full Words
**CSC173 Intelligent Systems Midterm Project**\
*Mindanao State University - Iligan Institute of Technology*\
**Student:** Keane Pharelle Ledesma, 2023-0079\
**Semester:** AY 2026-2027 Sem 1

[![Python](https://img.shields.io/badge/Python-3.12+-blue)](https://python.org) [![Model](https://img.shields.io/badge/Model-ByT5--small-orange)](https://huggingface.co/keaneph/cebuano-shortcut-byt5)

## Abstract
Bisaya speakers shorten words when they text (`dli` for `dili`, `lng` for `lang`), and these shortcuts break downstream tools. I built a normalizer that restores the full words and asked three questions: does a fine-tuned character-level model (ByT5-small) beat a plain dictionary, does sentence context help, and does it generalise to shortcut styles it never saw in training? The model is trained on 20,000 synthetic pairs generated from a team-reviewed rule list of 271 shortcut forms, then tested on 160 real messages written by 15 consenting participants. On the real test set the dictionary reduces errors by 36.6% (ERR, 95% CI 0.29 to 0.45) and the synthetic-only ByT5 by 25.5% (0.19 to 0.32), so the dictionary wins (paired difference -0.112, CI -0.180 to -0.050). The model is near-perfect on forms it saw (ERR 0.93 on the familiar synthetic test) but falls to roughly zero on held-out families, and fixes only 3.3% of unseen real forms. Fine-tuning on 40 real messages lifts ERR to 38.6% (+0.132, CI +0.029 to +0.235) and unseen forms to 25.3%. Sentence context gave no significant gain, a 7B instruction-tuned LLM with 5 examples did worse than doing nothing, and a perfect normalization improves machine translation by 3.7 chrF.

## Table of Contents
- [Introduction](#introduction)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation and Demo](#installation-and-demo)
- [Reproducing the Results](#reproducing-the-results)
- [Repository Layout](#repository-layout)
- [AI Use and Attribution](#ai-use-and-attribution)

## Introduction
### Problem Statement
Informal Cebuano text is full of shortcuts: dropped vowels, clipped words, merged words, stretched letters, digits. Spell-checkers and translators see them as unknown words. A dictionary fixes the forms it already knows, but people invent new ones constantly, so the useful question is how well a learned model carries over to forms nobody listed.

### Objectives
- Build a rule list of Bisaya shortcut families (F1 to F8) and generate synthetic training data from it.
- Fine-tune ByT5-small and compare it with a dictionary baseline on real messages collected from Bisaya speakers.
- Test generalisation to held-out shortcut families and to unseen forms, and check whether a few real messages help.
- Measure whether normalization helps machine translation.

## Methodology
### Data
- **Rules:** 271 unique shortcut-to-word rows in eight families, reviewed by the team and frozen (`rules/rules_FROZEN_v2.csv`). A 195-entry dictionary (S1) is built from them.
- **Base sentences:** 7,770 clean Cebuano sentences from CebuaNER, PhCodeSwitch and team-written lines.
- **Synthetic pairs:** the generator applies only team-reviewed rules (an earlier version with automatic vowel-dropping produced unrealistic forms and was rejected after a spot-check, 56 ok / 33 unrealistic / 11 wrong of 100). Final sets: train 20,000, dev 1,000, familiar test 1,000, held-out F7 test, held-out F8 test.
- **Real messages:** 15 participants with full consent answered everyday scenarios; 225 raw messages, 200 kept after cleaning. 40 are used as real dev data and 160 form the locked real test set (checksum recorded in the experiment log).

### Systems
| ID | System |
|----|--------|
| S0 | No change (copy the input) |
| S1 | Dictionary lookup |
| S2 | ByT5-small fine-tuned on synthetic pairs (seed 42), reads the whole sentence |
| S2-nc | Same model fed one word at a time (no context) |
| S4 | S2 further fine-tuned on the 40 real dev messages |
| S5 | Qwen2.5-7B-Instruct, 4-bit, 5-shot (LLM baseline) |

### Metric
**ERR** (error reduction rate) = (units fixed - correct units wrongly changed) / units that needed fixing. Zero means no net improvement and negative means the system broke more than it fixed. Confidence intervals are 95% bootstrap intervals; differences between systems are paired.

![Synthetic vs real](images/synthetic_vs_real.png)

## Experiments & Results
### Real test set (160 messages, 145 shortcut units)
| System | ERR (95% CI) | Fixed | Over-corrected | Detect F1 | Exact match |
|--------|--------------|-------|----------------|-----------|-------------|
| S0 no change | 0.000 | 0.0% | 0.0% | 0.0 | 36.9% |
| S1 dictionary | 0.366 (0.286 to 0.446) | 36.6% | 0.0% | 54.3 | 57.5% |
| S2 ByT5 | 0.255 (0.187 to 0.324) | 26.9% | 0.3% | 62.0 | 48.8% |
| S2-nc ByT5, no context | 0.193 (0.101 to 0.285) | 27.6% | 1.9% | 66.9 | 48.1% |
| **S4 ByT5 + 40 real** | **0.386 (0.273 to 0.492)** | **49.0%** | 2.3% | **74.5** | **57.5%** |
| S5 LLM (Qwen2.5-7B) | -0.055 (-0.180 to 0.057) | 18.6% | 5.4% | 46.2 | 35.0% |

Paired differences in ERR: S2 - S1 = -0.112 (-0.180 to -0.050); S2 - S2-nc = +0.060 (-0.024 to +0.152, context not significant); S4 - S2 = +0.132 (+0.029 to +0.235); LLM - S4 = -0.443 (-0.604 to -0.283).

### Seen versus unseen forms
| Subset | S1 dictionary | S2 ByT5 | S4 ByT5 + real |
|--------|---------------|---------|----------------|
| Seen forms (n=54) | 98.1% | 66.7% | 88.9% |
| **Unseen forms (n=91)** | 0.0% | 3.3% | **25.3%** |

The dictionary is nearly perfect on forms in its list and useless outside it. The synthetic-only model does not close that gap; a small amount of real data does.

### Synthetic tests
| Test set | S1 dictionary ERR | S2 ByT5 ERR |
|----------|-------------------|-------------|
| Familiar (F1 to F6) | 0.918 | 0.933 |
| Held-out F7 (digits) | -0.061 | -0.061 |
| Held-out F8 | -0.033 | -0.041 |

Both systems are near-perfect when the shortcut family was in training and go to or below zero on families they never saw, which matches the prediction for generalisation.

### Does normalization help translation?
Machine translation quality (chrF) of the real test messages, by what the translator is given:

| Translator input | chrF (95% CI) |
|------------------|---------------|
| Raw, as typed | 32.8 (29.4 to 36.6) |
| S1 dictionary | 34.9 (31.4 to 38.6) |
| S2 ByT5 | 34.4 (30.8 to 38.1) |
| S4 ByT5 + 40 real | 34.6 (31.2 to 38.3) |
| Perfect (human) | 36.5 (32.7 to 40.3) |

A perfect normalization is worth +3.7 chrF (1.0 to 6.5). The dictionary gives +2.0 (0.3 to 3.6); S4 gives +1.7 (-0.1 to 3.5), not significant.

![Translation chrF](images/translation_chrf.png)

### Demo
The web app takes a Bisaya message the way you would text it, restores the shortcuts, highlights each changed word, and translates the message to Japanese and English with and without normalization (translator: Meta NLLB-200, used only for the demo).

![Walkthrough](demo/demo_walkthrough.gif)

Here `dli` becomes `dili` and `txt lng` becomes `text lang`. Without normalization the Japanese translation falls apart; after normalization it reads as a normal sentence.

![Normalize and translate](images/app_normalize.png)

A second example, and a case where the model is wrong: it changes `kalamiii` to `kalami`, which is a different word.

![Thank-you example](images/app_thankyou.png)

![Limitation: kalamiii](demo/demo_limitation.gif)

![Limitation screenshot](images/app_limitation.png)

- Full demo video with English and Japanese subtitles: [`demo/COIL_demo_subtitled.mp4`](demo/COIL_demo_subtitled.mp4)
- Model on Hugging Face: [keaneph/cebuano-shortcut-byt5](https://huggingface.co/keaneph/cebuano-shortcut-byt5)

### Presentation (10th Collaborative Online International Learning)
Slides, in English and Japanese: [`demo/COIL_slides.pdf`](demo/COIL_slides.pdf) and [`demo/COIL_slides.pptx`](demo/COIL_slides.pptx).

| | |
|---|---|
| ![Introduction](images/slides/slide2.png) | ![Existing work](images/slides/slide3.png) |
| ![Methodology](images/slides/slide4.png) | ![Real vs synthetic results](images/slides/slide5.png) |
| ![Translation results](images/slides/slide6.png) | ![Summary](images/slides/slide7.png) |

## Discussion
- **Strengths:** results use frozen, hashed test data run once, paired bootstrap intervals, and several baselines including an LLM.
- **Limitations:** the real test set is small (160 messages, 145 shortcut units) and comes from a narrow group of speakers; some families have very few examples (F7 n=1); S4 is tuned on only 40 messages.
- **Insights:** synthetic data teaches the model the rule list, not shortcut-making in general. The dictionary is the right tool for known forms, and real data is what buys generalisation. The earlier automatic generator looked fine on paper and failed a human spot-check, so reviewing samples mattered more than tuning.

## Ethical Considerations
- **Consent and privacy:** participants confirmed age 18 or older, understood responses would contain no real names or private chats, and consented to anonymized use for this project. Names were removed from the shared data.
- **Bias:** speakers are from a small part of Mindanao; other Bisaya varieties may shorten words differently.
- **Misuse:** over-correction can change what someone meant, so the system reports over-correction rate alongside ERR.

## Conclusion
A dictionary beats a synthetic-only ByT5 on real messages (ERR 0.366 against 0.255) because the model cannot invent corrections for shortcut styles it never saw. Adding just 40 real messages makes ByT5 the best system (0.386, with 25.3% of unseen forms fixed). Future work: more real messages, combining the dictionary with the model, and testing on other Bisaya varieties.

## Installation and Demo
```bash
git clone https://github.com/keaneph/csc173.git
cd csc173/midterm/cebnorm/demo
pip install -r requirements.txt
python app.py
```
The app downloads the model `keaneph/cebuano-shortcut-byt5` from Hugging Face on first run.

## Reproducing the Results
1. Open `cebnorm_final.ipynb` on a free Colab T4 and run top to bottom: Part 1 rebuilds the data and checks it against the shipped files byte for byte, Part 2 trains ByT5, Part 3 is the demo.
2. `final_eval.ipynb` runs the real test set once and writes the tables in `outputs/final/`.
3. `coil_experiments.ipynb` runs the LLM baseline and the translation experiment (`outputs/coil/`).
4. `outputs/experiment_log.md` records every decision in date order.

**Not in git:** the trained weights (`model.safetensors`, about 1.2 GB each) are over GitHub's file limit. The final model is on Hugging Face (link above). The PhCodeSwitch dataset is a third-party repo; clone it with `git clone https://github.com/eemberda/phcodeswitch-dataset.git data/raw/phcodeswitch`.

## Repository Layout
- `cebnorm_final.ipynb`, `final_eval.ipynb`, `pipeline_b.ipynb`, `coil_experiments.ipynb`, `make_demo.ipynb`: notebooks
- `src/`: data building, generation, scoring scripts
- `rules/`: frozen shortcut rule lists
- `data/`: raw inputs, interim files, processed splits (including frozen and locked copies)
- `outputs/`: results, logs, per-run metrics, figures
- `demo/`: Gradio app
- `images/`: figures used in this README

## AI Use and Attribution
The first draft of the candidate rule list (about 330 rows) and about 130 of the 423 team sentences were drafted with AI and then reviewed and corrected by the team (see `outputs/experiment_log.md`). Models and data: ByT5-small, Qwen2.5-7B-Instruct, CebuaNER, PhCodeSwitch.
