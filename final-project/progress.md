# CSC173 Deep Computer Vision Project Progress Report
**Student:** Keane Pharelle Ledesma, 2023-0079
**Date:** December 13, 2026
**Repository:** [https://github.com/keaneph/csc173](https://github.com/keaneph/csc173) (course files); code in [https://github.com/keaneph/CSC173-DeepCV-Ledesma](https://github.com/keaneph/CSC173-DeepCV-Ledesma)

## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | 285 photos converted: 6,344 labelled books on 374 image halves |
| Pipeline (SAM 3 + Qwen3-VL + matching) | ✅ Completed | Runs end to end; web app working |
| Confidence model and risk-controlled accept rule | ✅ Completed | Fitted on dev photos, thresholds set on calibration photos |
| Baseline Evaluation | ✅ Completed | Hand-set rule vs CRC at 2%, 5%, 10% on 2,017 test books |
| Reader ablations (2B model, 1024 px crops) | ✅ Completed | 2B: 70.6% (-2.9 points); 1024 px: 73.6% (no real change) |
| Figures from saved runs (`src/tools/report.py`) | ✅ Completed | Table numbers and ECE 0.021 in `results/`; risk-coverage and failure figures in `images/` |
| Demo video and final README | ✅ Completed | Video linked in `presentation-link.md` and the README |

No model is trained from scratch or fine-tuned. SAM 3 and Qwen3-VL are used pretrained, so there are no training curves; the learned parts are the confidence model and the accept threshold.

## 1. Dataset Progress
- **Total images:** 285 high-resolution shelf photos (Library Dataset, public library in Spain); 229 photos yield located books
- **Train/Val/Test split (by photo):** 77 development / 76 calibration / 76 test; after retiring 3 smoke-test photos the test set is 73 photos (121 image halves) with 2,017 labelled books
- **Classes implemented:** no fixed class list; each spine is matched to one of 15,229 catalogue books or marked unidentified
- **Preprocessing applied:** long side downscaled, perspective rectification of each spine, automatic reading direction

**Sample data preview:**
![App screenshot](images/app.png)

## 2. Results So Far
Accept rules on the test books, from the same reads:

| Metric | Hand-set rule | CRC, alpha 5% |
|--------|---------------|---------------|
| Accepted | 61.7% | 77.4% |
| Zero-tap correct | 59.8% | **73.5%** |
| Wrong-confident | 1.14% | 3.07% |
| Wrong-confident, mean per photo | 1.33% | 3.42% |

- Reading loses 24.7 zero-tap points, segmentation 1.1, matching 0.7.
- All three risk budgets (2%, 5%, 10%) held, including on unseen library sections.
- Speed on a Colab T4: about 14.7 s for an image half with about 17 spines.
- Reader ablations: the 2B reader loses 2.9 points (CI 1.3 to 4.7) and reads about a quarter faster; 1024 px crops change nothing (73.6% against 73.5%) and take 21.8 s of reading per image half.
- Calibration on test: ECE 0.021, area under the risk-coverage curve 0.0129. Figures were made by `src/tools/report.py`.

![Scan demo](demo/scan.gif)

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| CUDA out of memory in the reader | ✅ Fixed | Retry after the failed attempt is released, per-step log-probs, `expandable_segments` allocator |
| `'tuple' object has no attribute 'float'` during a live scan | ✅ Fixed | Read scores from the tuple, made the hook fail-safe, added tests with the real library |
| ISBN bug in the label converter | ✅ Fixed | 3 of 6,510 catalogue keys changed, at most 1 test book; text-only wrong-confident rate 0.66% to 0.69%, noted in the paper |
| Slow scans on the free T4 | ✅ Improved | fp16 segmentation, batch of 24, automatic reading direction |
| Free Colab GPU limits | ⏳ Ongoing | Every run saves to Drive and every cell is resumable |
| Errors cluster within a photo | ✅ Handled | Photo-level conformal risk control instead of a spine-level bound |

## 4. Next Steps (Before Final Submission)
- [x] Run the reader ablations A7 (2B model) and A8 (1024 px crops) on Colab
- [x] Generate the figures with `src/tools/report.py`
- [x] Record the demo video and put the link in `presentation-link.md`
- [x] Re-run the last Colab cell with the fixed `report.py` and add `risk_coverage.png` and `failures.png`
- [x] Re-run the last Colab cell once more with the redrawn figure code (no overlapping labels) and replace `images/risk_coverage.png` and `images/failures.png`
- [x] Add the ablation results to the README

## Work Log
- **Nov 20 to 22:** built the pipeline, web app, evaluation tools and project document; ran the study on Colab.
- **Dec 2:** scanner-style animation, speed-ups, automatic reading direction, cleaner interface.
- **Dec 8:** full audit, ISBN fix, tests (103 passing), `src/tools/report.py`, reader ablation cells.
- **Dec 10 to 11:** course README, proposal and this report.
- **Dec 12:** ran the reader ablations and the report on Colab; added the results to the paper, README and this report.
- **Dec 13:** matched the adviser's final-project layout (`proposal.md`, `progress.md`, `results/`, `notebooks/`, `presentation-link.md`), added the AI-use and reproducibility sections.
