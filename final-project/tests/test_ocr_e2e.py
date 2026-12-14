"""Real OCR on the synthetic shelf. Slower (loads the model), so it is one test."""
import asyncio

from app.catalog import FakeCatalog
from app.demo import make_demo_shelf
from app.geometry import group_rows, warp_spine
from app.matcher import decide
from app.ocr import SpineReader
from app.segment.classical import ClassicalSegmenter


def test_synthetic_shelf_end_to_end():
    img, titles = make_demo_shelf(seed=2)
    polys = ClassicalSegmenter().segment(img)
    layout = group_rows(polys)
    reader, cat = SpineReader(), FakeCatalog()
    correct = 0
    for n, i in enumerate(sorted(range(len(polys)), key=lambda i: layout[i][1])):
        text = reader.read(warp_spine(img, polys[i])).text
        d = decide(text, asyncio.run(cat.search(text)))
        correct += d.status == "confirmed" and d.best.title == titles[n]
    assert correct >= 14, f"only {correct}/{len(titles)} identified"
