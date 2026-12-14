import numpy as np

from app.geometry import group_rows, iou, warp_spine


def rect(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def test_group_rows_orders_left_to_right_then_top_to_bottom():
    polys = [rect(200, 0, 50, 300), rect(0, 0, 50, 300), rect(100, 5, 50, 290),
             rect(110, 400, 50, 300), rect(0, 405, 50, 300)]
    layout = group_rows(polys)
    assert [r for r, _ in layout] == [0, 0, 0, 1, 1]
    order = [o for _, o in layout]
    assert sorted(order) == [0, 1, 2, 3, 4]
    assert order[1] < order[2] < order[0] < order[4] < order[3]


def test_group_rows_empty_and_single():
    assert group_rows([]) == []
    assert group_rows([rect(0, 0, 10, 100)]) == [(0, 0)]


def test_warp_makes_spine_upright_and_upscales_thin_ones():
    img = np.zeros((500, 400, 3), np.uint8)
    img[100:400, 150:190] = 255  # a 40 x 300 white spine
    crop = warp_spine(img, rect(150, 100, 40, 300))
    h, w = crop.shape[:2]
    assert h > w  # long side vertical
    assert w >= 96  # thin spine upscaled for OCR
    assert crop.mean() > 240


def test_warp_handles_a_book_lying_on_its_side():
    img = np.zeros((300, 500, 3), np.uint8)
    img[100:140, 50:350] = 255  # 300 x 40, horizontal
    crop = warp_spine(img, rect(50, 100, 300, 40))
    assert crop.shape[0] > crop.shape[1]


def test_iou():
    a, b = rect(0, 0, 10, 10), rect(5, 0, 10, 10)
    assert 0.25 < iou(a, b, (20, 20)) < 0.45
    assert iou(a, a, (20, 20)) == 1.0
