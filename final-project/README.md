# Shelf Scanner: Identifying Every Book in a Shelf Photo
**CSC173 Intelligent Systems Final Project**\
*Mindanao State University - Iligan Institute of Technology*\
**Student:** Keane Pharelle Ledesma, 2023-0079\
**Semester:** AY 2026-2027 Sem 1

[![Python](https://img.shields.io/badge/Python-3.12+-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.7+-orange)](https://pytorch.org)

## Abstract
Identifying every book in a photo of a bookshelf means segmenting thin, touching, tilted spines, reading short stylised text, and retrieving the right work from a large catalogue. Existing apps publish no accuracy figures and no bound on wrong additions. I built a modular, fully open pipeline (SAM 3 segmentation, perspective rectification, a Qwen3-VL-4B reader, and catalogue matching) and asked where accuracy is lost and whether the remaining uncertainty can become abstentions with a controlled wrong-answer rate. On held-out photos of the public Library Dataset (2,017 labelled books), oracle substitution shows reading costs 24.7 points of zero-tap accuracy, against 1.1 for segmentation and 0.7 for matching. A logistic confidence model with a threshold chosen by shelf-level conformal risk control raises the share of books named correctly with no user action from 59.8% to 73.5% (+13.6 points, 95% CI 11.9 to 15.4) at a 5% wrong-answer budget. The budget held at 2%, 5% and 10%, including on library sections never seen in calibration. Asking the same vision-language model to list the whole shelf at once reaches a set-level F1 of 0.45 against 0.71 for the per-spine pipeline. The contribution is the stage attribution, a risk-controlled accept rule that holds on real shelves, and a working web app.

## Table of Contents
- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [Reproducing the Results](#reproducing-the-results)
- [AI Use and Attribution](#ai-use-and-attribution)
- [References](#references)

## Introduction
### Problem Statement
Cataloguing a shelf by hand is slow, and apps that scan shelf photos give no accuracy figures and no limit on wrong additions. For school, department and home libraries in Mindanao, a scan that is right when it says it is right, and asks when it is unsure, is worth more than a higher headline accuracy that silently adds wrong books.

### Objectives
- Build a photo-to-books pipeline: outline spines, read them, match them to a catalogue.
- Find which stage loses the most accuracy using oracle substitution.
- Hold the wrong-confident rate under a chosen budget with shelf-level conformal risk control, and test it on unseen library sections.
- Ship a web app that shows each book with its confidence and exports to Goodreads CSV.

![Scan demo](demo/scan.gif)

## Related Work
- Library Dataset benchmark and image-text matching for large book collections [1].
- Segment Anything and SAM 3 for promptable segmentation [2], [3]; Qwen3-VL as the reader [4].
- Selective classification and risk control: conformal risk control [5], Learn then Test [6].
- Gap: published book-spine systems report end-to-end accuracy without saying where it is lost, and none bounds the rate of wrong confident answers. Bounds that treat spines as independent break on real shelves because errors cluster within a photo; here the photo is the unit.

## Methodology
### Dataset
- Source: Library Dataset [1]: 285 photos from a public library in Spain, 14 sections, and the library's 15,229-book list as the closed-set catalogue.
- Located books: 6,344 identified books on 374 image halves from 229 photos (about 2% could not be located and are excluded; 655 untitled objects are ignore regions).
- Split by original photo, frozen and hashed: 77 development, 76 calibration, 76 test. After retiring 3 smoke-test photos, test is 121 image halves from 73 photos with 2,017 labelled books.
- No preprocessing beyond downscaling the long side and rectifying each spine.

### Architecture
![App screenshot](images/app.png)
![One book open](images/detail.png)
- Segmentation: SAM 3, prompt "book spine", run in float32 in the study (float16 is an optional speed setting in the app).
- Rectification: perspective warp of each outline, reading direction chosen automatically.
- Reader: Qwen3-VL-4B-Instruct in float16, batch of 8 spines in the study (24 in the Colab app), log-probability confidence.
- Matching: catalogue search and ranking; the top match, margin and reader confidence feed the accept rule.
- Accept rule: logistic model on (match score, margin, reader confidence) fitted on development photos; threshold set on calibration photos by conformal risk control over shelves.
- No model is fine-tuned. The learned parts are the confidence model and the threshold.

| Setting | Value |
|-----------|-------|
| Reader batch size | 8 (study); 24 in the Colab app |
| Reader crop max side | 640 px |
| Precision | Reader float16; SAM 3 float32 |
| Risk budgets (alpha) | 2%, 5%, 10% |
| Hardware | Google Colab T4 |

### Reading code (excerpt)
```python
# src/app/reader.py: every spine is reported exactly once, with its confidence
results = reader.read_batch(crops, on_result=emit, on_pass=progress)
```

## Experiments & Results
### Metrics
Accept rules on the 2,017 labelled test books (from `paper/`):

| Rule | Accepted | Zero-tap correct | Wrong-confident | Per photo |
|------|----------|------------------|-----------------|-----------|
| Hand-set (score >= 78, margin >= 6) | 61.7% | 59.8% | 1.14% | 1.33% |
| CRC, alpha 2% | 58.5% | 57.7% | 0.20% | 0.15% |
| **CRC, alpha 5%** | **77.4%** | **73.5%** | 3.07% | 3.42% |
| CRC, alpha 10% | 85.0% | 77.0% | 7.09% | 8.38% |

All three budgets held. A spine-level Learn-then-Test bound realised 10.2% at a 10% target, the failure expected when errors cluster by photo.

Stage attribution (zero-tap points lost): reading 24.7, segmentation 1.1, matching 0.7. Whole-shelf listing by the same VLM: set-level F1 0.45 against 0.71 per spine.

Speed on a T4: about 14.7 s for an image half with about 17 spines (outlining 7.0 s, reading 13.1 s, matching 0.2 s; phases overlap).

Reader ablations (same outlines, CRC 5% rule, zero-tap correct):

| Row | Change | Zero-tap | O0 advantage (95% CI) |
|-----|--------|----------|-----------------------|
| O0 | Full system (4B reader, 640 px crops) | 73.5% | n/a |
| A7 | Qwen3-VL-2B reader | 70.6% | +2.9 points (1.3 to 4.7) |
| A8 | 1024 px crops | 73.6% | -0.1 points (-0.8 to 1.3), not significant |

The 2B reader is about a quarter faster (9.9 s against 13.1 s of reading per image half) but loses 2.9 points. Bigger crops did not help and took 21.8 s, so reader size matters more than input detail. Calibration on test: ECE 0.021, area under the risk-coverage curve 0.0129. The confidence tracks how often the top match is right, and the books it is most sure about (over 1,300 of them) are right 99% of the time.

![Calibration on test](images/reliability.png)

![Risk and coverage on test](images/risk_coverage.png)

A seeded sample of misread test spines: what the reader returned, and the true title.

![Misread spines](images/failures.png)

`src/tools/report.py` regenerates every table and figure here from the saved runs.

### Demo
![Scan demo](demo/scan.gif)

Demo video: [https://youtu.be/IplBvf5qSKs](https://youtu.be/IplBvf5qSKs)

## Discussion
- Strengths: the budget held on held-out photos and on unseen library sections; almost all lost accuracy is in one stage, so there is a clear place to improve.
- Limitations: one library, one camera session, mostly Catalan and Spanish books, closed-set catalogue; English home shelves and a full Open Library catalogue are untested. Labels exist only where the dataset authors' pipeline found text. Not run: raw-text ablation (A5), outline benchmark on public sets, open-set GPU run, comparison with commercial apps.
- Insights: bounds that treat spines as independent were too optimistic; treating the photo as the exchangeable unit made the guarantee hold. A bug in the ISBN handling of the label converter was found after the runs; it touches at most one test book, and the one affected text-only number moved from 0.66% to 0.69%.

## Ethical Considerations
- Bias: the benchmark is one Spanish library, so performance on other languages, scripts and old or damaged spines is unknown.
- Privacy: shelf photos can show personal reading habits or people in the background; the app stores photos locally and has no accounts.
- Misuse and harm: wrong books added to a collection are quiet errors, which is why the app abstains and shows confidence instead of auto-adding everything.

## Conclusion
A pipeline of open models identifies 73.5% of labelled books with no user action at a 5% wrong-answer budget, and the budget holds on held-out photos and unseen sections. Almost all remaining loss is in reading, 24.7 of 26.5 points. Future work: better spine reading (larger reader, sharper crops), English and home-shelf evaluation against a full Open Library catalogue, and a comparison with commercial apps.

## Installation
Needs Python 3.12 or newer.

1. Clone the repo and install the base requirements:
   ```bash
   git clone https://github.com/keaneph/CSC173-DeepCV-Ledesma.git
   cd CSC173-DeepCV-Ledesma
   pip install -r requirements.txt
   ```
2. Start the app in demo mode (offline, with a built-in demo shelf), then open http://127.0.0.1:8000 and press **Try the demo**:
   - Linux or macOS: `./run.sh --demo`
   - Windows PowerShell: `$env:SHELF_CATALOG="fake"; $env:PYTHONPATH="src"; uvicorn app.main:app_factory --factory --port 8000`
3. The base install uses a classical outline baseline and the RapidOCR reader, on CPU. The results in this report come from SAM 3 and Qwen3-VL-4B on a GPU. To use them, install PyTorch for your CUDA version, then `pip install -U transformers accelerate` and `pip install -r requirements/sam3.txt`, get access to SAM 3 on Hugging Face (accept Meta's SAM License), and start the app with `SHELF_SEGMENTER=sam3 SHELF_READER=qwen ./run.sh`. Or use the Colab notebook in `notebooks/`, which does all of this on a free T4 and gives a public link.

Full usage notes (settings, commands, speed table) are in `docs/usage.md` in the code repository.

## Reproducing the Results
1. Download the Library Dataset images and labels (see the README of the dataset's repository) and put the images on Google Drive under `shelf-study/`.
2. Open `notebooks/shelf_scanner_colab.ipynb` on a free Colab T4 and run the cells in order. Finished runs are saved to Drive and skipped on re-run, so it survives disconnects.
3. Cell 12 runs the test split once; cell 12d applies the calibrated accept rule and prints the paired comparisons; the last cell runs `python -m tools.report`, which writes `numbers.json` and the figures.
4. To redraw only the figures, run cells 2, 3, 6 and 7 (code, install, Drive paths, labels), then the last cell (17). In a new session the last cell fails with a NameError unless 6 and 7 ran first. It works from the saved runs on Drive, needs no GPU, and writes `risk_coverage.png`, `reliability.png` and `failures.png` to `runs/report/` on Drive. Copy them into `images/` to update the repository.
5. The numbers from my own runs are saved in `results/`.

No model is trained from scratch or fine-tuned. SAM 3 and Qwen3-VL are used as released (inference only). The only things I trained are the small logistic confidence model and the accept threshold.

## AI Use and Attribution
I used Claude (Anthropic) as a coding and writing assistant. All numbers in this report come from my saved Colab runs (`results/`), not from the assistant.

Other things I used:
- SAM 3 (Meta, SAM License) for outlining spines, and Qwen3-VL (Alibaba, Apache 2.0) for reading them, both without changes.
- RapidOCR / PP-OCR as the reader for the "PP-OCR reader" ablation.
- The Library Dataset [1] for photos, labels and the catalogue. The label conversion code is mine.
- Open Library for catalogue lookups inside the app.
- FastAPI, PyTorch, Hugging Face Transformers, OpenCV and other open-source libraries listed in `requirements.txt`.

## References
[1] A. Llabrés, A. U. Dey, D. Karatzas, E. Valveny, "Image-text matching for large-scale book collections," DAS, LNCS 14994, Springer, 2024.
[2] A. Kirillov et al., "Segment anything," ICCV, 2023.
[3] N. Carion et al., "SAM 3: Segment anything with concepts," ICLR 2026; arXiv:2511.16719.
[4] S. Bai et al., "Qwen3-VL technical report," arXiv:2511.21631, 2025.
[5] A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, T. Schuster, "Conformal risk control," ICLR 2024.
[6] A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan, L. Lei, "Learn then test," Ann. Appl. Stat., 19, 2025.

## GitHub Pages
Code repository: [https://github.com/keaneph/CSC173-DeepCV-Ledesma](https://github.com/keaneph/CSC173-DeepCV-Ledesma)
