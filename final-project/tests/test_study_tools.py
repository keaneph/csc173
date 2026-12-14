"""Tests for the study tooling: frozen catalogue, risk control, oracle evaluation, set-level scoring, loaders."""

import asyncio
import csv
import gzip
import json
import math
import sys

import numpy as np
import pytest

from app.catalog import FakeCatalog
from app.config import Settings
from app.demo import make_demo_shelf
from app.local_catalog import LocalCatalog, build_from_csv, build_from_ol_dump
from app.matcher import decide
from app.models import Book
from app.ocr import OcrResult
from app.risk import (Logistic, RiskRule, _binom_cdf, clopper_pearson_upper, ltt_threshold, risk_coverage,
                      start_from_dev)
from app.segment.classical import ClassicalSegmenter
from app.whole_shelf import parse_book_list
from tools.evaluate import evaluate, report, synthetic_items
from tools.split import assign
from tools.stats import cluster_bootstrap, paired_difference, set_prf, zero_tap


# --- frozen catalogue ------------------------------------------------------------------------------

def _dump(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for typ, key, rec in rows:
            f.write(f"{typ}\t{key}\t1\t2026-01-01T00:00:00\t{json.dumps(rec)}\n")


@pytest.fixture()
def ol_db(tmp_path):
    authors, works = tmp_path / "a.txt.gz", tmp_path / "w.txt.gz"
    _dump(authors, [("/type/author", "/authors/OL1A", {"name": "Frank Herbert"}),
                    ("/type/author", "/authors/OL2A", {"name": "George Orwell"}),
                    ("/type/author", "/authors/OL3A", {"name": "Brian Herbert"})])
    _dump(works, [
        ("/type/work", "/works/OL1W", {"title": "Dune", "authors": [{"author": {"key": "/authors/OL1A"}}],
                                       "first_publish_date": "1965"}),
        ("/type/work", "/works/OL2W", {"title": "Nineteen Eighty-Four", "subtitle": "A Novel",
                                       "authors": [{"author": {"key": "/authors/OL2A"}}]}),
        ("/type/work", "/works/OL3W", {"title": "Dune Messiah", "authors": [{"author": {"key": "/authors/OL1A"}}]}),
        ("/type/work", "/works/OL4W", {"title": "Dreamer of Dune", "authors": [{"author": {"key": "/authors/OL3A"}}]}),
        ("/type/redirect", "/works/OL9W", {"location": "/works/OL1W"}),
        ("/type/edition", "/books/OL1M", {"title": "ignored"}),
    ])
    out = tmp_path / "cat.db"
    n = build_from_ol_dump(out, works, authors, "2026-01-31", log=lambda *_: None)
    assert n == 4
    return LocalCatalog(out)


def test_local_catalog_retrieves_and_reranks(ol_db):
    books, trace = ol_db.lookup("DUNE FRANK HERBERT")
    assert {b.key for b in books} >= {"/works/OL1W", "/works/OL3W"}
    assert trace["calls"][0]["source"] == "local"
    d = decide("DUNE FRANK HERBERT", books)
    assert d.status == "confirmed" and d.best.key == "/works/OL1W" and d.best.year == 1965
    assert ol_db.meta["dump_date"] == "2026-01-31" and ol_db.meta["works"] == "4"


def test_local_catalog_prefix_fallback_and_subtitle(ol_db):
    books, trace = ol_db.lookup("Nineteenx Eightyy")  # every word damaged: exact match finds nothing
    assert trace["calls"][-1]["source"] == "local-prefix"
    assert books and books[0].key == "/works/OL2W" and books[0].title == "Nineteen Eighty-Four: A Novel"


def test_redirects_and_membership(ol_db):
    assert ol_db.resolve("/works/OL9W") == "/works/OL1W"
    assert ol_db.has("/works/OL9W") and not ol_db.has("/works/OL77W")
    assert ol_db.find_title("Dune", "Frank Herbert") == "/works/OL1W"
    assert asyncio.run(ol_db.search("")) == []


def test_csv_catalogue_keys_are_row_numbers(tmp_path):
    p = tmp_path / "books.csv"
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, ["title", "author"])
        w.writeheader()
        w.writerows([{"title": "Cien años de soledad", "author": "Gabriel García Márquez"},
                     {"title": "Dune", "author": "Frank Herbert"}])
    build_from_csv(tmp_path / "lib.db", p, "lib")
    cat = LocalCatalog(tmp_path / "lib.db")
    assert cat.lookup("cien anos de soledad")[0][0].key == "lib:0"  # accents folded both ways
    assert cat.lookup("Dune")[0][0].key == "lib:1"


# --- risk control -----------------------------------------------------------------------------------

def test_clopper_pearson_matches_closed_form_and_definition():
    assert abs(clopper_pearson_upper(0, 45, 0.1) - (1 - 0.1 ** (1 / 45))) < 1e-6
    for k, n in ((3, 100), (10, 400), (0, 5)):
        u = clopper_pearson_upper(k, n, 0.1)
        assert abs(_binom_cdf(k, n, u) - 0.1) < 1e-6 and u > k / n
    assert clopper_pearson_upper(5, 5, 0.1) == 1.0 and clopper_pearson_upper(0, 0, 0.1) == 1.0


def _synthetic_decisions(rng, n):
    conf = rng.uniform(0, 1, n)
    wrong = (rng.uniform(0, 1, n) > conf ** 0.5).astype(int)  # higher confidence, fewer errors
    return conf, wrong


def test_ltt_threshold_is_valid_in_simulation():
    """With delta = 0.1, the realised risk on fresh data may exceed alpha in at most ~10% of calibration draws."""
    rng = np.random.default_rng(0)
    test_conf, test_wrong = _synthetic_decisions(rng, 200_000)
    order = np.argsort(-test_conf)
    cum_risk = np.cumsum(test_wrong[order]) / np.arange(1, len(order) + 1)
    sorted_conf = test_conf[order]
    alpha, violations, trials = 0.1, 0, 200
    start = start_from_dev(_synthetic_decisions(rng, 1000)[0], 200)  # chosen on a separate dev draw
    certified = 0
    for _ in range(trials):
        c, w = _synthetic_decisions(rng, 1000)
        t = ltt_threshold(c, w, alpha, 0.1, start)
        certified += t["lambda"] is not None
        assert t["lambda"] is None or t["ucb"] <= alpha
        if t["lambda"] is not None:
            k = np.searchsorted(-sorted_conf, -t["lambda"], side="right")
            violations += cum_risk[k - 1] > alpha
    assert violations / trials <= 0.15  # 0.10 plus simulation noise
    assert certified / trials > 0.8  # and it is not vacuous: most draws certify a threshold


def test_crc_holds_with_clustered_errors():
    """Shelves where errors come in bursts: the shelf-level CRC bound must hold on average over fresh shelves."""
    from app.risk import crc_threshold
    rng = np.random.default_rng(3)

    def shelves(n):
        conf, wrong, grp = [], [], []
        for g in range(n):
            bad = rng.uniform() < 0.2  # a blurry photo: everything on it is shakier
            c = rng.uniform(0, 1, 25)
            p_wrong = (1 - c) * (0.9 if bad else 0.2)
            conf += c.tolist(); wrong += (rng.uniform(0, 1, 25) < p_wrong).astype(int).tolist(); grp += [g] * 25
        return np.array(conf), np.array(wrong), np.array(grp)

    test_c, test_w, test_g = shelves(4000)
    realised = []
    for _ in range(100):
        c, w, g = shelves(80)
        t = crc_threshold(c, w, g, 0.05)
        assert t["lambda"] is not None and t["bound"] <= 0.05
        acc = test_c >= t["lambda"]
        realised.append(np.mean([np.mean((acc & (test_w == 1))[test_g == k]) for k in range(4000)]))
    assert np.mean(realised) <= 0.05  # the guarantee is in expectation over calibration draws


def test_ltt_abstains_when_nothing_can_be_certified():
    t = ltt_threshold([0.9, 0.8, 0.7], [1, 1, 0], 0.05, start=0.95)
    assert t["lambda"] is None and t["coverage"] == 0.0
    rc = risk_coverage([0.9, 0.5, 0.0], [0, 1, 1])
    assert rc["risk"] == [0.0, 0.5] and rc["coverage"][-1] == pytest.approx(2 / 3)


def test_logistic_learns_the_direction_and_rule_round_trips(tmp_path):
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (400, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.1, 400) > 0.8).astype(int)
    m = Logistic().fit(X, y)
    assert m.w[0] > 0 and m.w[1] > 0
    assert m.predict([[0.95, 0.5, 0.9]])[0] > m.predict([[0.3, 0.0, 0.9]])[0]
    rule = RiskRule(m, 0.7, 0.05, 0.1, "test")
    rule.save(tmp_path / "r.json")
    back = RiskRule.load(tmp_path / "r.json")
    assert back.accept(95, 30, 0.9) == rule.accept(95, 30, 0.9)


def test_decide_uses_the_rule_when_given():
    books = [Book(key="1", title="Dune", authors=["Frank Herbert"]), Book(key="2", title="Dune Messiah", authors=["Frank Herbert"])]
    never = RiskRule(Logistic(), None, 0.05, 0.1)
    d = decide("Dune Frank Herbert", books, rule=never)
    assert d.status == "uncertain" and d.confidence == pytest.approx(0.5) and d.margin > 0
    always = RiskRule(Logistic(), 0.0, 0.05, 0.1)
    assert decide("Dune Frank Herbert", books, rule=always).status == "confirmed"


def test_pipeline_records_calibrated_confidence(tmp_path):
    from app.pipeline import Job, Pipeline
    from app.store import Store
    from tests.test_segment_and_pipeline import StubReader

    RiskRule(Logistic(w=[10.0, 5.0, 0.0], b=-6.0), 0.9, 0.05, 0.1).save(tmp_path / "r.json")
    cfg = Settings(data_dir=tmp_path, risk_model=tmp_path / "r.json")
    store = Store(tmp_path / "t.db")
    store.add_photo("p1", "sha", 920, 1012, "classical")
    img, _ = make_demo_shelf()
    pipe = Pipeline(cfg, store, ClassicalSegmenter(), StubReader(["Dune Frank Herbert"] * 16), FakeCatalog())
    job = Job("p1")

    async def go():
        await pipe.run(job, img)
        return [e async for e in job.stream()]

    events = asyncio.run(go())
    spines = [e["spine"] for e in events if e["type"] == "spine" and e["spine"]["status"] != "read"]
    assert len(spines) == 16
    assert all(s["status"] == "confirmed" and s["metrics"]["confidence"] >= 0.9 for s in spines)
    assert events[-1]["run"]["accept_rule"] == "calibrated"


# --- oracle evaluation ------------------------------------------------------------------------------

class TitleReader:
    """Reads crop i as the i-th scripted text: lets tests control the read stage exactly."""

    def __init__(self, texts):
        self.texts, self.i = texts, 0

    def read(self, crop):
        t = self.texts[self.i % len(self.texts)]
        self.i += 1
        return OcrResult(t, 0.9, "ccw")


class DropSegmenter:
    """Classical outlines with the first k dropped and one invented outline added."""
    name = "drop"

    def __init__(self, k):
        self.k = k

    def segment(self, image):
        polys = ClassicalSegmenter().segment(image)
        return polys[self.k:] + [[[0, 0], [30, 0], [30, 30], [0, 30]]]


def _run(items, seg, reader, mode="O0"):
    return asyncio.run(evaluate(items, seg, reader, FakeCatalog(), Settings(), mode))


def test_oracle_text_is_a_ceiling_and_failures_are_attributed():
    items = synthetic_items()[:2]
    garbage = TitleReader(["qqqq zzzz"])
    rec0, t0 = _run(items, DropSegmenter(2), garbage, "O0")
    s0 = report(rec0, t0)
    assert s0["zero_tap_correct"] == 0.0
    assert s0["first_failure"]["missed_outline"] == 4  # 2 dropped per photo
    assert s0["first_failure"]["unreadable"] == 28
    assert s0["invented_books"] == 0 and s0["outline_recall@0.5"] == pytest.approx(28 / 32)
    rec3, t3 = _run(items, None, None, "O3")
    s3 = report(rec3, t3)
    assert s3["zero_tap_correct"] == 1.0 and s3["first_failure"] == {"ok": 32}
    assert s3["set_f1"] == 1.0
    d, lo, hi = paired_difference(rec0, rec3, zero_tap, 200)
    assert d == pytest.approx(1.0)


def test_reverse_order_and_no_warp_rows_run():
    items = synthetic_items()[:1]
    r1, _ = _run(items, DropSegmenter(3), None, "R1")
    s = report(r1, [])
    assert s["first_failure"]["missed_outline"] == 3 and s["first_failure"]["ok"] == 13
    o2, _ = _run(items, None, TitleReader(["Dune Frank Herbert"]), "O2")
    assert all(r["found"] for r in o2)


def test_not_in_catalogue_books_are_scored_as_abstentions():
    img, titles, boxes = make_demo_shelf(seed=1, return_boxes=True)
    books = [{"polygon": b, "title": t, "work": "none"} for b, t in zip(boxes, titles)]
    rec, _ = _run([("p", "s", img, books)], None, None, "O3")
    s = report(rec, [])
    assert s["catalogue_coverage"] == 0.0
    # the system confidently names them (they ARE in the demo catalogue) -> counted as wrong, not right
    assert s["first_failure"] == {"wrong_accept_not_in_catalogue": 16} and s["wrong_confident_rate"] == 1.0


# --- statistics and set-level -----------------------------------------------------------------------

def test_set_prf_and_bootstrap():
    assert set_prf({"a", "b"}, {"a", "c"}) == (0.5, 0.5, 0.5)
    assert set_prf(set(), set()) == (1.0, 1.0, 1.0) and set_prf({'a'}, set())[0] == 0.0
    recs = [{"shelf": f"s{i % 5}", "truth": True, "accepted": True, "correct": i % 2 == 0} for i in range(50)]
    p, lo, hi = cluster_bootstrap(recs, zero_tap, 300)
    assert lo <= p <= hi


def test_whole_shelf_reply_parsing():
    assert parse_book_list('```json\n[{"title": "Dune", "author": "Frank Herbert"}, {"title": null}]\n```') == \
        [("Dune", "Frank Herbert")]
    cut = '[{"title": "Dune", "author": null}, {"title": "Emma", "author": "Jane Austen"}, {"title": "Ul'
    assert parse_book_list(cut) == [("Dune", ""), ("Emma", "Jane Austen")]
    assert parse_book_list("no books visible") == []


def test_setlevel_rows_and_title_fallback():
    from tools.setlevel import label_rows, prediction_row, report as set_report
    cat = FakeCatalog()
    truth = {"dune"}  # a label with no catalogue key: matched by normalised title
    rows = label_rows("p", "s", truth)
    rows.append(prediction_row("p", "s", "Dune Frank Herbert", 0.9, cat.books, truth, Settings()))
    rows.append(prediction_row("p", "s", "Emma Jane Austen zzz", 0.9, cat.books, truth, Settings()))
    s = set_report(rows)
    assert s["set_recall"] == 1.0 and s["accepted"] >= 1 and rows[1]["correct"]


# --- Library Dataset ----------------------------------------------------------------------------------

def _fake_library(tmp_path):
    """A miniature Library Dataset in its real file format, built from one synthetic shelf."""
    import cv2
    from app.catalog import _DEMO
    root, images = tmp_path / "library-dataset", tmp_path / "split_images"
    for d in ("data/annotations/extra_annotations", "data/target_lists"):
        (root / d).mkdir(parents=True)
    images.mkdir()
    img, titles, boxes = make_demo_shelf(seed=1, return_boxes=True)
    h, w = img.shape[:2]
    cv2.imwrite(str(images / "20221128_100000_0.jpg"), img)
    with (root / "data/target_lists/library_books.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, ["title", "author", "tag", "series", "ISBN"])
        wr.writeheader()
        for i, (t, au, *_) in enumerate(_DEMO):
            wr.writerow({"title": t, "author": au, "tag": f"T{i}", "ISBN": f"97800000000{i:02d}" if i % 2 else ""})
    idx = {t: i for i, (t, *_) in enumerate(_DEMO)}
    cols = ["image_name", "mask_id", "title", "author", "tag", "isbn", "not_book", "not_in_db",
            "segmentation_merged_books", "series", "section", "ocr"]
    rows, lines = [], []
    for k, (t, box) in enumerate(zip(titles, boxes)):
        i = idx[t]
        rows.append({"image_name": "20221128_100000_0.jpg", "mask_id": k, "title": t, "author": _DEMO[i][1],
                     "tag": f"T{i}", "isbn": f"97800000000{i:02d}" if i % 2 else "", "not_book": "False",
                     "not_in_db": "True" if k == 0 else "False", "segmentation_merged_books": "False",
                     "series": "", "section": "Novel" if k < 8 else "Poesia", "ocr": f"{t.upper()} T{i}"})
        bx = np.asarray(box, float)
        cx, cy = (float(v) for v in bx.mean(0))
        poly = [{"X": (cx - 8) / w, "Y": (cy - 60) / h}, {"X": (cx + 8) / w, "Y": (cy - 60) / h},
                {"X": (cx + 8) / w, "Y": (cy + 60) / h}, {"X": (cx - 8) / w, "Y": (cy + 60) / h}]
        lines.append({"DetectedText": t.upper(), "Type": "LINE", "Geometry": {"Polygon": poly}})
    rows.append({**rows[1], "mask_id": 99, "title": "", "not_book": "True", "ocr": "SECTION LABEL"})
    rows[2] = {**rows[2], "title": ""}  # a spine the authors could not identify -> ignore region
    with (root / "data/annotations/library_books_annotations.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, cols)
        wr.writeheader()
        wr.writerows(rows)
    arr = np.empty(1, dtype=object)
    arr[0] = {"ocr_text": "", "raw_ocr": lines, "image_path": "data/images/split/20221128_100000_0.jpg"}
    np.save(root / "data/annotations/extra_annotations/raw_ocr_line.npy", arr, allow_pickle=True)
    return root, images, titles


def test_library_convert_locates_books_and_maps_keys(tmp_path):
    from tools.library_dataset import convert
    root, images, titles = _fake_library(tmp_path)
    stats = convert(root, images, tmp_path / "labels")
    assert stats["images"] == 1 and stats["books"] == 15 and stats["unidentified_ignored"] == 1
    assert stats["not_in_catalogue"] == 1  # the not_in_db row; the not_book row is dropped
    data = json.loads((tmp_path / "labels" / "20221128_100000_0.json").read_text())
    assert data["shelf"] == "20221128_100000" and len(data["books"]) == 16
    assert sum(bool(b.get("ignore")) for b in data["books"]) == 1
    assert all(b["anchor_norm"] and (b.get("ignore") or b["work"].startswith(("lib:", "none"))) for b in data["books"])


def test_library_benchmark_runs_per_spine_and_text_only(tmp_path):
    from app.local_catalog import build_from_csv
    from tools.evaluate import load_dir
    from tools.library_dataset import convert
    root, images, _ = _fake_library(tmp_path)
    convert(root, images, tmp_path / "labels")
    build_from_csv(tmp_path / "lib.db", root / "data/target_lists/library_books.csv", "lib")
    cat = LocalCatalog(tmp_path / "lib.db")
    items = load_dir(tmp_path / "labels")
    assert len(items) == 1 and not isinstance(items[0][2], np.ndarray)  # images load lazily
    cfg = Settings()
    rec, _ = asyncio.run(evaluate(items, ClassicalSegmenter(), None, cat, cfg, "R1"))
    s = report(rec, [])
    assert s["outline_recall@0.5"] == 1.0  # every anchor covered by a predicted outline
    assert s["first_failure"] == {"ok": 14, "wrong_accept_not_in_catalogue": 1}
    assert s["spines"] == 15 and s["invented_books"] == 0  # the ignore region is neither
    for mode in ("T", "C"):
        rec, _ = asyncio.run(evaluate(items, None, None, cat, cfg, mode))
        s = report(rec, [])
        assert s["spines"] == 15 and s["zero_tap_correct"] >= 0.8, (mode, s)
    # open-set: a catalogue with books held out -> those labels count as "not in catalogue"
    build_from_csv(tmp_path / "lib_ho.db", root / "data/target_lists/library_books.csv", "lib", holdout_frac=0.5, seed=1)
    ho = LocalCatalog(tmp_path / "lib_ho.db")
    held = set(json.loads(ho.meta["holdout_keys"]))
    assert held and not any(ho.has(k) for k in held)
    rec, _ = asyncio.run(evaluate(items, None, None, ho, cfg, "T"))
    s = report(rec, [])
    assert 0 < s["catalogue_coverage"] < 1 and s["correct_abstention_rate"] is not None
    with pytest.raises(SystemExit, match="needs true outlines"):
        asyncio.run(evaluate(items, None, None, cat, cfg, "O1"))


def test_npy_loader_refuses_code(tmp_path):
    import pickle

    from tools.library_dataset import load_ocr_lines

    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))

    arr = np.empty(1, dtype=object)
    arr[0] = Evil()
    np.save(tmp_path / "evil.npy", arr, allow_pickle=True)
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        load_ocr_lines(tmp_path / "evil.npy")


def test_section_split_and_filter(tmp_path, monkeypatch):
    from tools import split
    from tools.evaluate import load_dir
    from tools.library_dataset import convert
    root, images, _ = _fake_library(tmp_path)
    convert(root, images, tmp_path / "labels")
    monkeypatch.setattr(sys, "argv", ["split", str(tmp_path / "labels"), "--key", "section",
                                      "--out", str(tmp_path / "sections.json")])
    assert split.main() == 0
    sp = json.loads((tmp_path / "sections.json").read_text())
    assert sp["key"] == "section" and set(sp["assign"]) == {"Novel"}  # one image: its first book's section
    got = load_dir(tmp_path / "labels", sp["assign"]["Novel"], sp)
    assert len(got) == 1


# --- split, calibrate, freeze -----------------------------------------------------------------------

def test_split_balances_spines_and_is_deterministic():
    counts = {f"shelf{i}": 10 + (i * 7) % 30 for i in range(30)}
    s = assign(counts)
    assert s == assign(counts) and set(s.values()) == {"dev", "calib", "test"}
    per = {k: sum(c for sh, c in counts.items() if s[sh] == k) for k in ("dev", "calib", "test")}
    total = sum(counts.values())
    assert all(abs(v / total - 1 / 3) < 0.05 for v in per.values())


def test_calibrate_cli_end_to_end(tmp_path, monkeypatch):
    from tools import calibrate
    rng = np.random.default_rng(2)

    def records(n, shelf):
        out = []
        for i in range(n):
            s = rng.uniform(40, 100)
            right = rng.uniform() < (s - 40) / 60
            out.append({"photo": f"{shelf}{i // 20}", "shelf": f"{shelf}{i // 40}", "truth": True, "found": True,
                        "in_catalogue": True, "top1_correct": bool(right), "score": s, "margin": s / 5,
                        "reader_conf": 0.9, "accepted": s > 78, "correct": bool(right and s > 78)})
        return out

    for name, n in (("dev", 400), ("calib", 600), ("test", 600)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records(n, name)))
    monkeypatch.setattr(sys, "argv", ["calibrate", "--dev", str(tmp_path / "dev.jsonl"), "--calib",
                                      str(tmp_path / "calib.jsonl"), "--test", str(tmp_path / "test.jsonl"),
                                      "--shift", str(tmp_path / "test.jsonl"), "--alpha", "0.2", "--min-accept", "100",
                                      "--out", str(tmp_path / "risk")])
    assert calibrate.main() == 0
    rep = json.loads((tmp_path / "risk_report.json").read_text())
    entry = rep["rules"][0]
    assert entry["calibration"]["lambda"] is not None and entry["calibration"]["ucb"] <= 0.2
    assert entry["test"]["coverage"] > 0 and "shift_recalibrated" in entry
    assert entry["crc"]["calibration"]["bound"] <= 0.2 and "held" in entry["crc"]["test"]
    assert RiskRule.load(tmp_path / "risk_a0.2.json").threshold == entry["calibration"]["lambda"]


def test_freeze_detects_edits(tmp_path, monkeypatch):
    from tools import freeze
    (tmp_path / "a.json").write_text('{"books": []}')
    monkeypatch.setattr(sys, "argv", ["freeze", str(tmp_path), "--out", str(tmp_path / "FROZEN.json")])
    assert freeze.main() == 0
    monkeypatch.setattr(sys, "argv", ["freeze", str(tmp_path), "--check", str(tmp_path / "FROZEN.json")])
    assert freeze.main() == 0
    (tmp_path / "a.json").write_text('{"books": [1]}')
    assert freeze.main() == 1
    assert not math.isnan(1.0)


def test_qwen_rotation_choice_and_confidence():
    from app.reader import choose_reading, mean_logprobs, reading_confidence
    upside_down = ("ccw", '{"title": "Cien anos de", "author": null}', -1.9)
    upright = ("cw", '{"title": "Cien años de soledad", "author": "Gabriel García Márquez"}', -0.2)
    empty = ("ccw", '{"title": null, "author": null}', -0.1)
    assert choose_reading([upside_down, upright])[0] == "cw"
    assert choose_reading([empty, upside_down])[1] == "Cien anos de"  # a confident empty answer never wins
    assert choose_reading([empty]) is None
    ids = np.array([[5, 6, 0, 0], [7, 8, 9, 0]])
    lps = np.array([[-0.1, -0.3, -9.0, -9.0], [-1.0, -1.0, -1.0, -9.0]])
    assert mean_logprobs(ids, lps, 0) == pytest.approx([-0.2, -1.0])
    assert reading_confidence(-0.2, True) > reading_confidence(-0.2, False) > reading_confidence(-2.0, True)
    assert reading_confidence(float("-inf"), True) == 0.0


def test_anchor_fallback_and_duplicates_are_not_invented():
    from tools.evaluate import match_spines
    truth = [{"anchor": [[[10, 10], [20, 10], [20, 90], [10, 90]]]}]
    half = [[0, 50], [30, 50], [30, 100], [0, 100]]  # covers 40% of the anchor: below 0.5, above 0.2
    assert match_spines([half], truth, (120, 120)) == {0: 0}
    poly_truth = [{"polygon": [[10, 10], [20, 10], [20, 90], [10, 90]]}]
    assert match_spines([half], poly_truth, (120, 120)) == {}  # true outlines keep the strict IoU rule


def test_burning_seen_shelves(tmp_path, monkeypatch):
    from tools import split
    (tmp_path / "splits.json").write_text(json.dumps({"a": "test", "b": "dev", "c": "test"}))
    (tmp_path / "smoke.jsonl").write_text(json.dumps({"shelf": "a"}) + "\n" + json.dumps({"shelf": "b"}) + "\n")
    monkeypatch.setattr(sys, "argv", ["split", str(tmp_path), "--out", str(tmp_path / "splits.json"),
                                      "--burn-from", str(tmp_path / "smoke.jsonl")])
    assert split.main() == 0
    assert json.loads((tmp_path / "splits.json").read_text()) == {"a": "burned", "b": "burned", "c": "test"}


def test_two_phase_segmentation_cache(tmp_path):
    from tools.evaluate import segment_all
    items = synthetic_items()[:2]
    cfg = Settings()
    path = tmp_path / "seg.json"
    first = segment_all(items, ClassicalSegmenter(), cfg, path, "classical|tiles=1")
    assert set(first) == {"synthetic1", "synthetic2"} and path.exists()

    class Boom:
        def segment(self, image):
            raise AssertionError("should have used the cache")

    again = segment_all(items, Boom(), cfg, path, "classical|tiles=1")
    assert again == first
    rec, t = asyncio.run(evaluate(items, None, TitleReader(["Dune Frank Herbert"]), FakeCatalog(), cfg, "O0",
                                  cached=again))
    assert report(rec, t)["outline_recall@0.5"] == 1.0


def test_audit_sample_and_score(tmp_path, monkeypatch):
    import cv2
    from tools import audit
    img, _, boxes = make_demo_shelf(seed=1, return_boxes=True)
    cv2.imwrite(str(tmp_path / "p.jpg"), img)
    recs = [{"truth": False, "accepted": True, "polygon": [[round(x), round(y)] for x, y in boxes[i]],
             "image_path": str(tmp_path / "p.jpg"), "photo": "p", "read": "Dune", "top1_title": "Dune",
             "spurious_kind": "invented", "correct": False} for i in range(5)]
    recs += [{"truth": True, "accepted": True, "correct": True} for _ in range(95)]
    (tmp_path / "r.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    monkeypatch.setattr(sys, "argv", ["audit", "sample", str(tmp_path / "r.jsonl"), "--n", "3",
                                      "--out", str(tmp_path / "a")])
    assert audit.main() == 0 and (tmp_path / "a" / "sheet_01.jpg").exists()
    rows = list(csv.DictReader((tmp_path / "a" / "audit.csv").open()))
    assert len(rows) == 3
    for r, v in zip(rows, ("y", "y", "n")):
        r["verdict"] = v
    with (tmp_path / "a" / "audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    monkeypatch.setattr(sys, "argv", ["audit", "score", str(tmp_path / "a" / "audit.csv"), "--records",
                                      str(tmp_path / "r.jsonl")])
    assert audit.main() == 0
    lo, hi = audit.wilson(1, 3)
    assert 0 < lo < 1 / 3 < hi < 1


def test_calibrate_labelled_scope_drops_unlabelled_outlines(tmp_path, monkeypatch):
    from tools import calibrate
    calibrate.SCOPE = "labelled"
    rows = [{"truth": True, "found": True}, {"truth": False, "found": True}, {"truth": True, "found": False}]
    assert calibrate.decisions(rows) == [rows[0]]
    calibrate.SCOPE = "all"
    assert calibrate.decisions(rows) == rows[:2]


def test_redecide_matches_live_rule(tmp_path):
    """Re-scoring hand-set records under a rule gives the same decisions as running with that rule."""
    from tools.redecide import redecide
    items = synthetic_items()[:2]
    reader = TitleReader(["Dune Frank Herbert", "qqq zzz", "Emma Jane Austen"])
    rule = RiskRule(Logistic(w=[8.0, 4.0, 0.0], b=-6.0), 0.8, 0.05, 0.1)
    hand, _ = asyncio.run(evaluate(items, ClassicalSegmenter(), reader, FakeCatalog(), Settings(), "O0"))
    reader.i = 0
    live, _ = asyncio.run(evaluate(items, ClassicalSegmenter(), reader, FakeCatalog(), Settings(), "O0", rule=rule))
    post = redecide(hand, rule)
    key = lambda rs: [(r["accepted"], r["correct"], r.get("first_failure")) for r in rs]
    assert key(post) == key(live)


def test_pipeline_exposes_all_calibrated_budgets(tmp_path):
    from app.pipeline import Pipeline
    from app.store import Store
    m = Logistic(w=[10.0, 5.0, 0.0], b=-6.0)
    for a, t in ((0.02, 0.95), (0.05, 0.8), (0.1, 0.6)):
        RiskRule(m, t, a, 0.0).save(tmp_path / f"risk_crc_a{a:g}.json")
    RiskRule(Logistic(w=[1.0, 1.0, 1.0]), 0.5, 0.05, 0.0).save(tmp_path / "risk_crc_a0.07.json")  # other model: skipped
    cfg = Settings(data_dir=tmp_path, risk_model=tmp_path / "risk_crc_a0.05.json")
    pipe = Pipeline(cfg, Store(tmp_path / "s.db"), ClassicalSegmenter(), None, FakeCatalog())
    assert [b["alpha"] for b in pipe.budgets] == [0.02, 0.05, 0.1] and pipe.rule.alpha == 0.05


def test_fast_mask_nms_matches_reference():
    """The box-limited duplicate removal must give exactly the polygons of the original full-image version."""
    import cv2
    from app.segment.sam3 import masks_to_polygons, masks_to_polygons_reference
    rng = np.random.default_rng(1)
    for _ in range(15):
        H, W = int(rng.integers(200, 600)), int(rng.integers(300, 800))
        ms = []
        for _ in range(int(rng.integers(3, 20))):
            m = np.zeros((H, W), np.uint8)
            cx, cy = float(rng.integers(-10, W + 10)), float(rng.integers(0, H))
            box = cv2.boxPoints(((cx, cy), (float(rng.integers(10, 80)), float(rng.integers(H // 3, H))),
                                 float(rng.uniform(-15, 15)))).astype(np.int32)
            cv2.fillPoly(m, [box], 1)
            ms.append(m)
        ms += [np.roll(m, 2, axis=1) for m in ms[:3]]
        M, S = np.stack(ms), rng.random(len(ms))
        assert masks_to_polygons(M, S, H, W) == masks_to_polygons_reference(M, S, H, W)


def _fake_reader(mode, good="cw", fail=()):
    """A QwenReader without the model: spines read in direction `good` give a title, the other gives nothing."""
    import threading
    from app.reader import QwenReader
    r = QwenReader.__new__(QwenReader)
    r.rotation, r.batch_size, r._lock, r.calls = mode, 24, threading.Lock(), []

    def _pass(crops, idx, rotation, on_row=None):
        r.calls.append((rotation, list(idx)))
        ans = [(('{"title": "Book %d", "author": "A"}' % i) if rotation == good and i not in fail else "{}", 5, -0.2)
               for i in idx]
        if on_row is not None:  # answers finish out of order, as they do inside a real batch
            for j in sorted(range(len(idx)), key=lambda j: (idx[j] * 7) % 5):
                on_row(idx[j], *ans[j])
        return ans
    r._pass = _pass
    return r


def test_auto_rotation_picks_the_shelf_direction():
    from app.reader import probe_indices
    for good in ("cw", "ccw"):
        r = _fake_reader("auto", good)
        out = r.read_batch([np.zeros((300, 40, 3), np.uint8)] * 20)
        probe = probe_indices(20)
        assert r.last_direction == good
        assert [c[0] for c in r.calls] == ["cw", "ccw", good]          # probe both ways, then the rest once
        assert sorted(r.calls[2][1] + probe) == list(range(20))
        assert all(o.text.startswith("Book") and o.rotation == good for o in out)


def test_auto_rotation_retries_only_unread_spines():
    r = _fake_reader("auto", "cw", fail={7})
    out = r.read_batch([np.zeros((300, 40, 3), np.uint8)] * 20)
    assert r.calls[-1] == ("ccw", [7])  # one retry, the other way, for the one spine with no title
    assert out[7].text == ""


def test_fixed_rotation_modes_unchanged():
    r = _fake_reader("cw-first", "cw")
    r.read_batch([np.zeros((300, 40, 3), np.uint8)] * 5)
    assert r.calls == [("cw", [0, 1, 2, 3, 4])]
    r = _fake_reader("both", "cw")
    r.read_batch([np.zeros((300, 40, 3), np.uint8)] * 3)
    assert [c[0] for c in r.calls] == ["ccw", "cw"]


def test_live_results_each_spine_once_and_final():
    """on_result fires once per spine, with exactly the result read_batch returns; passes are announced."""
    for mode in ("auto", "cw-first", "ccw-first", "both"):
        r = _fake_reader(mode, "cw", fail={3})
        live, passes = {}, []
        out = r.read_batch([np.zeros((300, 40, 3), np.uint8)] * 12,
                           on_result=lambda i, res: live.setdefault(i, []).append(res),
                           on_pass=lambda idx, rot: passes.append((rot, idx)))
        assert sorted(live) == list(range(12)) and all(len(v) == 1 for v in live.values()), mode
        assert all(live[i][0] == out[i] for i in range(12)), mode
        assert [p[0] for p in passes] == [c[0] for c in r.calls], mode


def test_posthoc_a5_and_openset(tmp_path):
    import csv
    from app.local_catalog import LocalCatalog, build_from_csv
    from tools.posthoc import a5, openset
    rows = [("Dune", "Frank Herbert"), ("Sapiens", "Yuval Noah Harari"), ("The Hobbit", "J. R. R. Tolkien"),
            ("Educated", "Tara Westover")]
    src = tmp_path / "books.csv"
    with open(src, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["title", "author"])
        w.writerows(rows)
    db = tmp_path / "c.db"
    build_from_csv(db, src, key_prefix="lib")
    cat = LocalCatalog(db)
    keys = {b.title: b.key for t, _ in rows for b in cat.lookup(t)[0][:1]}
    recs = [{"shelf": f"s{i % 2}", "truth": True, "found": True, "true_title": t, "true_key": keys[t],
             "read": f"{t} {a}", "reader_conf": 0.9, "cer": 0.0 if i % 2 == 0 else 0.3} for i, (t, a) in enumerate(rows)]
    out = a5(recs)
    assert out["n"] == 4 and out["raw_read_exact_title"]["mean"] == 0.5
    res = openset(recs, cat, None)
    assert res["books_in_catalogue"]["mean"] == 1.0 and res["missing_books_named_anyway"] is None


def test_flip_label_turns_anchors_and_outlines():
    from tools.flip_photos import flip_label
    lab = {"image": "a.jpg", "shelf": "p1", "books": [{"title": "Dune", "anchor_norm": [[[0.1, 0.2], [0.3, 0.4]]],
                                                       "polygon": [[10, 20], [30, 40]]}]}
    out = flip_label(lab, "b.jpg", 100, 200)
    b = out["books"][0]
    assert out["shelf"] == "p1_flipped" and out["image"] == "b.jpg"
    assert b["anchor_norm"] == [[[0.9, 0.8], [0.7, 0.6]]] and b["polygon"] == [[90, 180], [70, 160]]
    assert lab["books"][0]["polygon"] == [[10, 20], [30, 40]]  # the original label is untouched
