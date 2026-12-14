"""Set-level evaluation, for runs where truth is "which books are in this photo", not per-spine outlines.

Used by the whole-shelf baseline (A6, on our labelled photos) and the Library Dataset (whose labels list the books
in each image). Two kinds of rows are written, both readable by tools.calibrate and tools.stats.set_level:
  label rows       one per true book: truth=True, found=False, true_key set (they define the true set)
  prediction rows  one per decision: truth = (its top candidate is in the true set), found=True
A prediction row with truth=True counts as right if accepted; any other accepted row is a wrong confident answer.
"""

from __future__ import annotations

from app.matcher import decide, normalize


def label_rows(photo: str, shelf: str, true_keys: set[str], in_catalogue=lambda k: True) -> list[dict]:
    return [{"photo": photo, "shelf": shelf, "kind": "label", "truth": True, "found": False, "true_key": k,
             "in_catalogue": in_catalogue(k), "accepted": False, "correct": False, "top1_correct": False,
             "score": 0.0, "margin": 0.0, "reader_conf": 0.0, "cer": None, "pred_key": None} for k in sorted(true_keys)]


def prediction_row(photo: str, shelf: str, text: str, reader_conf: float, books, true_keys: set[str], cfg,
                   rule=None, extra: dict | None = None) -> dict:
    d = decide(text, books, cfg.accept_score, cfg.accept_margin, rule, reader_conf)
    top1 = d.candidates[0][0] if d.candidates else None
    key = None
    if top1:  # labels without a catalogue key fall back to the normalised main title
        title_key = normalize(top1.title.split(":")[0])
        key = top1.key if top1.key in true_keys or title_key not in true_keys else title_key
    hit = bool(key and key in true_keys)
    accepted = d.status == "confirmed"
    return {"photo": photo, "shelf": shelf, "kind": "prediction", "truth": hit, "found": True, "true_key": None,
            "in_catalogue": True, "read": text, "reader_conf": reader_conf, "cer": None, "score": d.score,
            "margin": d.margin, "conf": d.confidence, "top1_key": top1.key if top1 else None,
            "top1_title": top1.title if top1 else None, "top1_correct": hit, "accepted": accepted,
            "correct": accepted and hit, "pred_key": key if accepted else None, **(extra or {})}


def report(records: list[dict]) -> dict:
    from tools.stats import cluster_bootstrap, set_level

    preds = [r for r in records if r.get("kind") == "prediction"]
    acc = [r for r in preds if r["accepted"]]
    wrong = [r for r in acc if not r["correct"]]
    labels = [r for r in records if r.get("kind") == "label"]
    out = {"photos": len({r["photo"] for r in records}), "true_books": len(labels), "decisions": len(preds),
           "accepted": len(acc), "wrong_accepted": len(wrong),
           "selective_risk": len(wrong) / len(acc) if acc else None, **set_level(records)}
    p, lo, hi = cluster_bootstrap(records, lambda rs: set_level(rs)["set_f1"] or 0.0)
    out["set_f1_ci95"] = [round(lo, 4), round(hi, 4)]
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}
