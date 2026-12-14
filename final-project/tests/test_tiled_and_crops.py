import numpy as np

from app.geometry import warp_spine
from app.matcher import decide
from app.models import Book
from app.segment.tiled import TiledSegmenter, merge_duplicates


def rect(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


class GridSegmenter:
    """Pretend model: finds every 'spine' (a bright column 20 px wide every 50 px) in whatever it is given."""
    name = "fake"

    def segment(self, image):
        h, w = image.shape[:2]
        return [rect(x, 0, 20, h) for x in range(0, w - 19, 50) if image[h // 2, x + 10].max() > 200]


def test_tiles_find_each_spine_once():
    img = np.zeros((400, 1000, 3), np.uint8)
    for x in range(0, 1000, 50):
        img[:, x:x + 20] = 255
    found = TiledSegmenter(GridSegmenter(), 2).segment(img)
    xs = sorted(round(min(p[0] for p in poly)) for poly in found)
    assert len(found) == 20 and len(set(xs)) == 20  # each spine once, none doubled by the tile overlap


def test_merge_keeps_the_larger_outline_and_drops_fragments():
    whole, fragment, other = rect(100, 0, 30, 300), rect(100, 0, 30, 120), rect(200, 0, 30, 300)
    kept = merge_duplicates([fragment, other, whole])
    assert len(kept) == 2 and whole in kept and fragment not in kept


def test_leaning_book_crop_ignores_its_neighbour():
    img = np.zeros((300, 300, 3), np.uint8)
    img[:, 100:150] = (0, 0, 255)   # neighbour: red
    img[:, 150:200] = (0, 255, 0)   # our spine: green
    crop = warp_spine(img, rect(150, 0, 50, 300), mask_outside=True)
    assert crop[:, :, 1].mean() > 200 and crop[:, :, 2].mean() < 30


def test_no_junk_guesses_are_offered():
    books = [Book(key="1", title="Making Money", authors=["Terry Pratchett"])]
    d = decide("Making Certain It Goes On The Collected Poems of Richard Hugo", books)
    assert d.status == "uncertain" and d.candidates == []
