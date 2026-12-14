# Shelf Scanner (books)

![A shelf being scanned: the lamp passes over the spines and each book locks in as it is identified](../../demo/scan.gif)

Upload a photo of a bookshelf. The app finds each spine, reads it, identifies the book, and
shows the shelf as an interactive picture: each book is outlined, a click opens the details,
← → step along the shelf, and the search box lights up matches.

## What is in this folder

| Path | What it is |
|---|---|
| `src/app/`, `src/web/` | The web app (FastAPI back end, plain JS front end) |
| `src/tools/`, `tests/` | The study tools and 103 automated tests (10 of them need PyTorch and are skipped without it) |
| `../notebooks/shelf_scanner_colab.ipynb` | The Colab notebook: cells 1 to 5 run the app, cells 6 onward run the study. In Colab, cell 2 clones this repository. |
| `paper/` | The paper in IEEE conference format (PDF) and its LaTeX source (upload `.tex`, `IEEEtran.cls` and `detail.png` to Overleaf) |
| `LICENSE`, `CITATION.cff` | MIT licence for this project's code (models, data and fonts keep their own terms); how to cite it |
| `docs/` | This guide |
| `../demo/`, `../images/`, `../results/`, `samples/` | The scan recordings, figures, saved result tables and the demo shelf photo |
| `requirements/` | Extra requirements: `sam3.txt` (GPU segmenter) and `dev.txt` (tests and figures) |

The study's data and results are not in this folder: they live in Google Drive under `MyDrive/shelf-study/`
(the Library Dataset images and `runs/`, including the calibrated rules the app's Strictness setting loads).

## Run it on Colab (GPU)

1. Runtime, Change runtime type, T4 GPU. Add your Hugging Face token as the Colab secret `HF_TOKEN` (with access to facebook/sam3).
2. File, Upload notebook: `final-project/notebooks/shelf_scanner_colab.ipynb`. Run cells 1 to 4; cell 2 clones this repository from GitHub.
3. Optional: cells 6 and 7 for the study's Strictness setting and the library catalogue. Then run cell 5 and open its link.

## Running the tools

The code lives in `src/`. `./run.sh` and the tests set the path for you. For `python -m tools...` commands, run them from the `final-project/code/` folder with `PYTHONPATH=src` (on Windows PowerShell: `$env:PYTHONPATH="src"`).

## Run it locally (CPU)

```bash
python3 -m venv .venv && .venv/bin/pip install -r ../requirements.txt   # Python 3.12+
./run.sh --demo        # offline: built-in demo shelf + a 20-book demo catalogue
SHELF_CONTACT_EMAIL=you@example.com ./run.sh   # real lookups on Open Library
```

On Windows, `run.sh` does not work (it expects a `.venv/bin` folder). In PowerShell, after `pip install -r ../requirements.txt`:

```powershell
$env:SHELF_CATALOG="fake"; $env:PYTHONPATH="src"   # demo mode; leave SHELF_CATALOG unset for real lookups
uvicorn app.main:app_factory --factory --port 8000
```

Open http://127.0.0.1:8000. In `--demo` mode press **Try the demo**. Otherwise upload a photo.
Set `SHELF_CONTACT_EMAIL` for real use: Open Library allows 3 requests/second with a named
User-Agent and 1/second without, and the app paces itself accordingly. Every answer is cached
in SQLite (`data/shelf.db`), so rescanning is fast.

## How it works

photo → **segment** each spine → straighten + group into shelf rows → **read** (title and author; reading direction chosen per shelf)
→ **catalogue search** (Open Library; Google Books as a second source if `SHELF_GOOGLE_BOOKS_KEY`
is set) → **fuzzy match** (accept only a high score with a clear margin over the runner-up, otherwise
a best guess with the top 3 to pick from) → results stream to the browser as they arrive.

| Part | Choice |
|---|---|
| Segmentation | SAM 3 text prompt "book spine" (`SHELF_SEGMENTER=sam3`, GPU) or a CPU classical fallback (default) |
| Reader | `SHELF_READER=qwen`: Qwen3-VL 4B (free, GPU) answers "title and author" per spine. `rapidocr` (default, CPU): RapidOCR 3.10 / PP-OCRv6 small |
| Matching | rapidfuzz |
| Backend | FastAPI + SQLite, server-sent events |
| Frontend | plain JS + SVG overlay, no build step |

### Using the app
- **Solid mint outline**: identified (or picked by you). **Dashed light blue**: a best guess, check it. **Faint**: unreadable.
- **While a shelf is scanned**, a lamp bar crosses the photo like a flatbed scanner's: it travels down at an even
  pace, then returns quickly and dimmed, and flickers on for the next pass. On every spine still being read, the
  part it has passed fills with faint scan lines. A small label on the photo shows "Reading 9 of 16" and the
  seconds so far. Books are read together in one batch, and each one is reported the moment its own answer is
  finished, so they
  complete in the order their answers end, not left to right. When a book is identified, corner brackets close
  in on it and its outline turns mint. Hover any spine to see its title and how long it took to read.
- Click a spine (or a bar in the strip under the photo) to open the details panel: the spine cut from your photo,
  the book, what was read on the spine, how sure it is, the alternatives (`1`–`3` picks one), a catalogue search,
  and **How it was found** (reader, rotation, reading and lookup time, which catalogue answered, cache, the exact
  queries).
- **Export to Goodreads** saves the identified books in Goodreads' import format (StoryGraph reads it too); **Download list** saves every spine with its status.
- `←` `→` walk the shelf, `/` searches this shelf (matches stay lit, the rest darkens), `Esc` closes the panel.
- **This scan**, under the photo, shows elapsed time (live while scanning), books per minute, outlining time,
  average reading and lookup time per book, photo size, the segmenter, reader and catalogue in use, catalogue
  requests and cache hits, model tokens and the accept rule. Per-book timings download as CSV or JSON.
- **Strictness** (Careful / Balanced / Relaxed) appears when `SHELF_RISK_MODEL` points at a calibrated rule from
  `tools.calibrate`: each setting is a calibrated threshold (2%, 5%, 10% wrong-answer budget), applied instantly
  without rescanning.
- **Download list** saves the shelf as CSV. Fonts are bundled (SIL Open Font License), so the page needs no
  third-party requests.

## Speed settings

Measured on 3 Library Dataset photos on a free Colab T4 (`python -m tools.speedtest photo.jpg ...`):

| Setting | Effect | Accuracy |
|---|---|---|
| Box-limited duplicate removal (always on) | outlining 3.8 s -> 0.7 s per photo | identical polygons |
| `SHELF_SAM3_FP16=1` | part of the above | 75/76 outlines matched, mean IoU 0.99 |
| `SHELF_QWEN_BATCH=24` | reading 1.7x faster | 75/76 readings identical |
| `SHELF_QWEN_ROTATION=auto` (default) | reads 6 spines per shelf both ways, the rest once | not part of the evaluated system |

Together, the first three took a scan from about 20 s to 10.6 s per photo while reading every spine both ways
(`both`). `auto` reads most spines once, so it is faster still (not yet timed).

**Reading direction.** English spines read top-to-bottom and Catalan/Spanish ones bottom-to-top, so a vertical
spine must be turned the right way before it is read. `auto` (the default) reads six spines spread along each shelf
both ways, keeps the direction that gives more titles for the rest of the shelf, and retries the other direction only
for spines that still have no title, so mixed shelves work too. `cw-first` / `ccw-first` fix one direction (the
study used `cw-first`, chosen on dev photos); `both` reads every spine both ways (about 2x the reading time).

**Reproducing the paper.** The study's notebook cells set `SHELF_QWEN_ROTATION=cw-first` and leave
`SHELF_SAM3_FP16` unset (float32), so its numbers reproduce exactly; the speed settings above are for the app.

## GPU setup (SAM 3)

The SAM 3 backend needs a CUDA GPU, PyTorch 2.7+ and access to the gated checkpoint:
1. Request access to SAM 3 on its Hugging Face page and accept Meta's SAM License.
2. Install PyTorch for your CUDA version (pytorch.org), then `pip install -U transformers accelerate` (the Qwen3-VL reader) and `pip install -r requirements/sam3.txt`.
3. `hf auth login`, then `SHELF_SEGMENTER=sam3 SHELF_READER=qwen ./run.sh`.

Tested on a Colab T4 with the `sam3` 0.1.4 package (the study's test runs and the speed test). The package does
not ship its tokenizer vocabulary, so the first run downloads it once from GitHub.

## The classical fallback is a baseline, not the product
It cuts the shelf at strong vertical edges between upright books on a level shelf. It works on
tidy, straight-on photos and is the baseline SAM 3 has to beat. Leaning, stacked, cluttered or
very colourful shelves will confuse it. On the synthetic demo shelves it finds every spine; that
says nothing about real photos.

## Which reader is best on your shelves? Measure it
```bash
python -m tools.label photos/shelf1.jpg      # numbers every spine, writes shelf1.json: type each title in
python -m tools.bakeoff photos/ --readers rapidocr,qwen,paddlevl   # paddlevl needs paddlepaddle + paddleocr[doc-parser]
python -m tools.evaluate photos/             # end-to-end accuracy with the active settings
```
The Qwen reader ran on a Colab T4 for every test run in the study; its generation code is also covered by tests
that run it with the installed `transformers` on a tiny local model (`tests/test_reader_generation.py`).

## Tests and evaluation

```bash
.venv/bin/pip install -r requirements/dev.txt && .venv/bin/pytest
.venv/bin/python -m tools.evaluate --synthetic          # sanity check on generated shelves
.venv/bin/python -m tools.evaluate my_labelled_photos/  # real numbers; see the docstring for the label format
```
The Open Library client is tested against a mocked transport. The study used the frozen library catalogue
instead, so its numbers do not depend on the live API.

## Evaluation (how the numbers in the project document were made)
The project document defines the research question, hypotheses and gates; these are the tools for each step.
The Colab notebook's Part 2 runs them in order, saving to Google Drive.

| Step | Command | What it gives |
|---|---|---|
| Frozen catalogue | `python -m tools.build_catalog --works ol_dump_works_latest.txt.gz --authors ol_dump_authors_latest.txt.gz --out data/catalog.db --dump-date YYYY-MM-DD` | Offline SQLite FTS5 index of an Open Library dump: same answer key every run, no rate limit |
| Label | `python -m tools.label photo.jpg --shelf NAME [--prefill --reader qwen]` | Outlines + title, author, work key or `"none"`, legible, tags |
| Split, freeze | `python -m tools.split photos/ --out photos/splits.json`; `python -m tools.freeze photos/ --out FROZEN.json` | Split by physical shelf, never reshuffled; label hashes |
| Evaluate | `python -m tools.evaluate photos/ --mode O0\|O1\|O2\|O3\|R1 [--no-warp] --catalog local --out run.jsonl` | Per-decision records, first-failure labels, metrics with shelf-level bootstrap intervals |
| Calibrate | `python -m tools.calibrate --dev dev.jsonl --calib calib.jsonl --alpha 0.05 [--scope labelled] [--test test.jsonl]` | Confidence model + thresholds: shelf-level conformal risk control (primary) and Learn then Test (secondary) |
| No catalogue (A5), open set | `python -m tools.posthoc a5 run.jsonl`; `python -m tools.posthoc openset run.jsonl --catalog-db holdout.db [--rule risk_crc_a0.05.json]` | Both from a finished run's saved reads: no GPU |
| Reading direction | `python -m tools.flip_photos lib_labels/ flipped/ --splits splits.json --split test`, then evaluate it with `SHELF_QWEN_ROTATION=auto` and `cw-first` | Photos turned upside down read like English spines: tests `auto` without new labels |
| Re-decide | `python -m tools.redecide run.jsonl --rule risk_crc_a0.05.json --out run_crc05.jsonl` | Applies a calibrated rule to finished reads, so rules are compared on identical reads |
| Audit | `python -m tools.audit sample run.jsonl --n 100 --out audit/`; then `tools.audit score audit/audit.csv --records run.jsonl` | Hand check of acceptances on unlabelled outlines, with a Wilson interval |
| Report | `python -m tools.report runs/ --labels lib_labels/` | Every number and figure in the paper, recomputed from the saved runs: accept-rule table with intervals, risk-coverage curve, reliability diagram (ECE), a seeded gallery of misreads. No GPU |
| Compare | `python -m tools.compare a.jsonl b.jsonl [--metric zero_tap\|wrong_confident\|set_f1\|top1]` | Paired difference, shelf-level bootstrap |
| Whole-shelf baseline | `python -m tools.whole_shelf photos/ --catalog-db data/catalog.db --out a6.jsonl` | Ablation A6, scored set-level (GPU) |
| Public outlines | `python -m tools.benchmark_coco IMAGES ANN.json --segmenter sam3` | Outline recall/precision on COCO-format spine sets |
| Library Dataset | `python -m tools.library_dataset convert REPO --images SPLIT_IMAGES --out lib_labels/` | Converts the public dataset's per-spine labels (located by its OCR lines) into this label format: the main benchmark, no labelling needed |

Modes: **O0** full system · **O1** true outlines · **O2** true outlines, no warp · **O3** true outlines + true text
(matching ceiling) · **R1** predicted outlines + true text (reverse order) · **T** / **C** text only: true titles,
or the label's own OCR text (the Library Dataset's commercial OCR). Without true outlines the stage losses are
matching = 1 − T, segmentation = T − R1, reading = R1 − O0. Run on GPU for the study: SAM 3, Qwen3-VL (per spine
and whole shelf). Never run: PaddleOCR-VL. `tools.calibrate` writes two rules per α: `risk_crc_a*.json` (primary, conformal
risk control over shelves) and `risk_a*.json` (Learn then Test over spines, optimistic when spines correlate).

## This scan
**This scan**, under the photo, shows the segmenter, reader, catalogue, library versions, accept rule and timings, with links to
the per-spine CSV and the full JSON record (`/api/photos/<id>/metrics.csv`, `.json`). Each book's `read_ms` is the
time from when its reading started to its final answer; `t_read_done_ms` is when that was, counted from the start
of the scan.

## Settings (environment variables, all optional)
`SHELF_READER` (rapidocr|qwen) · `SHELF_QWEN_MODEL` (Qwen/Qwen3-VL-4B-Instruct) · `SHELF_QWEN_BATCH` (8; the
Colab app cell uses 24) · `SHELF_QWEN_MAX_SIDE` (640) · `SHELF_QWEN_ROTATION` (auto|cw-first|ccw-first|both; default
auto) · `SHELF_SAM3_FP16` (0; the Colab app cell uses 1) · `SHELF_TILES` (1) ·
`SHELF_SEGMENTER` (classical|sam3) · `SHELF_CATALOG` (openlibrary|local|fake) · `SHELF_CATALOG_DB` ·
`SHELF_RISK_MODEL` (calibrated accept rule from `tools.calibrate`) · `SHELF_CONTACT_EMAIL` ·
`SHELF_GOOGLE_BOOKS_KEY` · `SHELF_DATA_DIR` · `SHELF_MAX_UPLOAD_MB` · `SHELF_ACCEPT_SCORE` (78) ·
`SHELF_ACCEPT_MARGIN` (6) · `SHELF_MIN_OCR_CONF` (0.35) · `SHELF_DEMO` (shows **Try the demo**; on by default with
the demo catalogue). The hand-set thresholds are first guesses; `SHELF_RISK_MODEL` replaces them with a calibrated rule.

## Known limits
- The RapidOCR reader reads Latin script only. The Qwen reader handles the Library Dataset's Catalan and Spanish; other scripts are untested.
- Up to a few hundred spines per photo are fine, but a lookup costs about 0.33 s each at the 3 req/s limit (cache hits are free).
- Label fix after the study: the Library Dataset converter now reads ISBNs correctly. It changed 3 of 6,510 catalogue keys and at most one test book; rerun text-only, only the held-out wrong-confident rate moved (0.66% to 0.69%, as the paper now reports). The GPU rows were not rerun.
- No accounts or multi-user separation: it is a single-user local app. Photos are stored under `data/`.
