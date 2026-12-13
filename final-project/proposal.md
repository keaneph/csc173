# CSC173 Deep Computer Vision Project Proposal
**Student:** Keane Pharelle Ledesma, 2023-0079
**Date:** December 5, 2026

## 1. Project Title
Shelf Scanner: Identifying Every Book in a Shelf Photo, with a Controlled Rate of Wrong Answers

## 2. Problem Statement
Cataloguing a bookshelf by hand is slow, and existing apps that read a shelf photo publish no accuracy figures and no limit on wrong additions to your library. The task is hard because spines are thin, touching and often tilted, their text is short and stylised, and the right work must then be found in a large catalogue. This project builds a photo-to-books pipeline and measures where its accuracy is lost, then turns the remaining uncertainty into abstentions so that the share of confident wrong answers is held below a chosen budget. It is relevant locally to school, department and personal libraries that want an inventory without typing titles one by one.

## 3. Objectives
- Build a pipeline that outlines every spine in a shelf photo, reads it, and matches it to a catalogue entry.
- Measure which stage (segmentation, reading, matching) loses the most accuracy, using oracle substitution on held-out photos.
- Choose an accept/abstain rule with shelf-level conformal risk control so the wrong-answer rate stays under 2%, 5% or 10%, and check that it holds on unseen library sections.
- Ship a working web app that shows each book with its confidence, and exports the result.

## 4. Dataset Plan
- Source: Library Dataset (Llabrés et al., DAS 2024), a public set of 285 high-resolution shelf photos from a library in Spain, with per-object labels and the library's 15,229-book list as the closed-set catalogue.
- Classes: not a fixed class list; each spine is matched to one of the 15,229 catalogue books or marked unidentified.
- Acquisition: public download; the labels are converted by `src/tools/library_dataset.py` (6,344 identified books on 374 image halves). Splits are by original photo and frozen: 77 development, 76 calibration, 76 test photos.

## 5. Technical Approach
- Architecture sketch: photo, then SAM 3 spine outlines, then perspective rectification of each spine, then a Qwen3-VL reader, then catalogue search and ranking, then a logistic confidence model with a conformal-risk-control threshold, then accept or ask the user.
- Model: SAM 3 (text prompt "book spine") for segmentation; Qwen3-VL-4B-Instruct for reading, with a log-probability confidence. Both are used pretrained; the learned parts are the confidence model and the accept threshold.
- Framework: PyTorch and Hugging Face Transformers, FastAPI for the app.
- Hardware: Google Colab, free T4 GPU.

## 6. Baseline, Metrics and Feasibility
- Baselines: a classical edge-based spine splitter, PP-OCR (RapidOCR) as the reader, and asking the same vision-language model to list the whole shelf at once.
- Metrics: zero-tap correct (books named correctly with no user action), wrong-confident rate, set-level F1 for whole shelves, and each stage's loss using oracle substitution.
- Feasibility: all models are pretrained and run on a free Colab T4; the dataset is public.

## 7. Expected Challenges & Mitigations
- Challenge: reading is expected to be the weakest stage (stylised, rotated text).
- Solution: automatic reading-direction detection, batched reading in fp16, and a calibrated reader confidence so doubtful books go to the user instead of being added wrongly.
- Challenge: labels exist only where the dataset authors' pipeline found text, so real but unlabelled books look like false positives.
- Solution: score on labelled books and audit acceptances on unlabelled outlines by hand.
- Challenge: free-tier GPU limits.
- Solution: save every run to Drive and make each evaluation cell resumable.
