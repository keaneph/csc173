import io
import json

import cv2
from fastapi.testclient import TestClient

from app.catalog import FakeCatalog
from app.config import Settings
from app.demo import make_demo_shelf
from app.main import create_app


def jpeg_bytes():
    img, _ = make_demo_shelf()
    return cv2.imencode(".jpg", img)[1].tobytes()


def make_client(tmp_path, **kw):
    cfg = Settings(data_dir=tmp_path, catalog="fake", demo=True)
    return TestClient(create_app(cfg, reader=False, catalog=FakeCatalog(), **kw))


def events(client, pid):
    with client.stream("GET", f"/api/photos/{pid}/events") as r:
        return [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:")]


def test_scan_then_stream_then_replay_and_dedupe(tmp_path):
    with make_client(tmp_path) as c:
        r = c.post("/api/scan", files={"file": ("shelf.jpg", io.BytesIO(jpeg_bytes()), "image/jpeg")})
        assert r.status_code == 200 and not r.json()["cached"]
        pid = r.json()["photo_id"]
        evs = events(c, pid)
        assert evs[0]["type"] == "outlines" and len(evs[0]["spines"]) == 16 and evs[-1]["type"] == "done"
        assert c.get(f"/api/photos/{pid}/image").headers["content-type"] == "image/jpeg"
        again = c.post("/api/scan", files={"file": ("shelf.jpg", io.BytesIO(jpeg_bytes()), "image/jpeg")}).json()
        assert again["cached"] and again["photo_id"] == pid
        replay = events(c, pid)  # served from SQLite on a finished photo
        assert replay[0]["type"] == "outlines" and replay[-1]["type"] == "done"


def test_rejects_non_images_and_oversize(tmp_path):
    with make_client(tmp_path) as c:
        r = c.post("/api/scan", files={"file": ("x.jpg", io.BytesIO(b"not an image"), "image/jpeg")})
        assert r.status_code == 400
    cfg = Settings(data_dir=tmp_path / "small", max_upload_mb=0)
    with TestClient(create_app(cfg, reader=False, catalog=FakeCatalog())) as c:
        r = c.post("/api/scan", files={"file": ("x.jpg", io.BytesIO(jpeg_bytes()), "image/jpeg")})
        assert r.status_code == 413


def test_unknown_photo_and_path_traversal(tmp_path):
    with make_client(tmp_path) as c:
        assert c.get("/api/photos/nope/events").status_code == 404
        assert c.get("/api/photos/..%2Fshelf/image").status_code == 404
        assert c.get("/api/photos/ABCDEF123456/image").status_code == 404   # not an id this app makes
        assert c.get("/api/photos/abcdef123456/image").status_code == 404   # well formed, never stored
        assert c.post("/api/photos/nope/spines/0/correct", json={"key": "k", "title": "t"}).status_code == 404


def test_correct_endpoint(tmp_path):
    with make_client(tmp_path) as c:
        pid = c.post("/api/demo").json()["photo_id"]
        events(c, pid)
        r = c.post(f"/api/photos/{pid}/spines/0/correct", json={"key": "k", "title": "Picked", "authors": ["Me"]})
        assert r.status_code == 200 and r.json()["status"] == "corrected"
        assert c.post(f"/api/photos/{pid}/spines/99/correct", json={"key": "k", "title": "t"}).status_code == 404


def test_manual_search_endpoint(tmp_path):
    with make_client(tmp_path) as c:
        r = c.get("/api/search", params={"q": "dune herbert"})
        assert r.status_code == 200 and r.json()[0]["title"] == "Dune"
        assert c.get("/api/search", params={"q": "x"}).status_code == 400


def test_metrics_exports(tmp_path):
    with make_client(tmp_path) as c:
        pid = c.post("/api/demo").json()["photo_id"]
        events(c, pid)
        r = c.get(f"/api/photos/{pid}/metrics.csv")
        assert r.status_code == 200 and "text/csv" in r.headers["content-type"]
        header = r.text.splitlines()[0].split(",")
        assert {"read_ms", "lookup_ms", "spine_total_ms", "matched_source", "openlibrary_calls"} <= set(header)
        j = c.get(f"/api/photos/{pid}/metrics.json").json()
        assert j["run"]["segmenter"] and "spines" in j
        assert c.get("/api/photos/nope/metrics.csv").status_code == 404
