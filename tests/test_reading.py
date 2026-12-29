"""Reading a page: pages without text, and staying usable while reading."""
import threading

import numpy as np
import pytest

from ocr import documents, registry
from ocr.engines.paddle import PaddleEngine
from ocr.interfaces import OcrLine


class Pipeline:
    def __init__(self, result):
        self.result = result

    def predict(self, image):
        return [self.result]


def engine(result):
    made = PaddleEngine()
    made._model = Pipeline(result)
    return made


def test_a_photo_without_text_is_not_an_error():
    """The pipeline leaves the angles out when it finds nothing."""
    image = np.zeros((40, 60, 3), np.uint8)
    empty = dict(rec_texts=[], rec_scores=[], rec_polys=[])
    assert engine(empty)._pass(image) == []
    assert engine({})._pass(image) == []


def test_missing_angles_do_not_lose_text():
    quad = [[0, 0], [50, 0], [50, 12], [0, 12]]
    found = engine(dict(rec_texts=["Harbour"], rec_scores=[.9], rec_polys=[quad]))._pass(
        np.zeros((40, 60, 3), np.uint8))
    assert [line.text for line in found] == ["Harbour"]


def test_the_page_can_be_shown_while_it_is_read(tmp_path):
    begun, finish = threading.Event(), threading.Event()

    class Slow:
        name = "slow"

        def read(self, image):
            begun.set()
            finish.wait(20)
            return []

    before = registry.get("ocr")
    registry.override("ocr", Slow())
    try:
        store = documents.Store(tmp_path)
        doc = store.create(documents.png(np.full((80, 90, 3), 240, np.uint8)), "blank.png")
        reader = threading.Thread(target=doc.detect, args=(0,))
        reader.start()
        assert begun.wait(10)
        done = threading.Event()
        threading.Thread(target=lambda: (doc.current(0), done.set())).start()
        assert done.wait(5), "The page waited for the text"
        finish.set()
        reader.join(10)
        assert doc.regions(0) == []
    finally:
        finish.set()
        registry.override("ocr", before)


def _finish(work, read):
    """Drive a reading generator with a stand-in for the recogniser."""
    answer = None
    while True:
        try:
            answer = read(work.send(answer))
        except StopIteration as done:
            return done.value


def _line(text, score, quad):
    return OcrLine(text, score, np.array(quad, float))


def test_a_line_turned_upside_down_by_mistake_is_read_again():
    """"PARKING" upside down gave "AN": only letters that look alike both ways survived."""
    from ocr.engines.lines import settle
    page = np.full((60, 200, 3), 255, np.uint8)
    page[20:30, 20:60] = 0                     # Ink at the start of the line
    flipped = _line("AN", .7, [[180, 40], [10, 40], [10, 10], [180, 10]])
    read = lambda crop: ("PARKING", .99) if crop[:, :60].min() < 90 else ("AN", .7)
    line, = _finish(settle(page, [flipped]), read)
    assert line.text == "PARKING"
    assert np.allclose(line.quad, [[10, 10], [180, 10], [180, 40], [10, 40]])


def test_a_second_reading_never_shortens_or_guesses():
    from ocr.engines.lines import settle
    page = np.full((60, 200, 3), 255, np.uint8)
    quad = [[10, 10], [180, 10], [180, 40], [10, 40]]
    keep, = _finish(settle(page, [_line("Harbour", .8, quad)]), lambda crop: ("Har", .99))
    assert keep.text == "Harbour" and keep.confidence == .8
    sure, = _finish(settle(page, [_line("Harbour", .99, quad)]), None)
    assert sure.text == "Harbour"


@pytest.mark.parametrize("turns", [1, 2, 3])
def test_lines_of_a_turned_page_are_listed_in_reading_order(turns):
    from ocr.engines.lines import ordered
    quads = {}
    for k in range(3):                         # Three rows of two cells on an upright page
        for j in range(2):
            x, y = 10 + 100 * j, 10 + 30 * k
            quads[f"{k}{j}"] = np.array([[x, y], [x + 80, y], [x + 80, y + 14], [x, y + 14]], float)
    for _ in range(turns):                     # Turn the page clockwise
        quads = {n: np.stack([400 - q[:, 1], q[:, 0]], 1) for n, q in quads.items()}
    lines = [_line(n, .99, q) for n, q in quads.items()]
    lines.sort(key=lambda v: (v.quad[:, 1].min(), v.quad[:, 0].min()))
    assert [v.text for v in ordered(lines)] == ["00", "01", "10", "11", "20", "21"]


def test_the_server_image_installs_what_the_desktop_does_except_paddle():
    from pathlib import Path
    root = Path(__file__).parent.parent
    lines = lambda name: {v for v in (root / name).read_text().split() if v}
    assert {v for v in lines("requirements.txt") if not v.startswith("paddle")} == \
        lines("requirements-hosted.txt")


@pytest.mark.parametrize("size", [(640, 480), (800, 800), (1600, 1184), (1184, 1600), (832, 2016)])
def test_detection_in_tiles_covers_every_pixel_once(size):
    from ocr.engines import onnx
    page = np.random.default_rng(1).integers(0, 255, (*size, 3), np.uint8)
    calls = []

    def look(job):
        calls.append(job[1].shape)
        return job[1][:, :1]                   # A model that answers with its own input
    whole, tiled = (_finish(onnx.detect(page, t), look) for t in (None, 800))
    assert np.array_equal(whole, tiled)
    assert max(max(shape[2:]) for shape in calls[1:]) <= 800


def test_empty_paper_is_not_searched_for_text():
    from ocr.engines import onnx
    rng = np.random.default_rng(2)
    grain = np.clip(225 + rng.normal(size=(800, 800, 1)) * 9 + np.linspace(-40, 20, 800)[None, :, None],
                    0, 255).repeat(3, 2).astype(np.uint8)
    assert onnx.blank(grain)
    faint = grain.copy()
    import cv2
    cv2.putText(faint, "small faint print", (300, 400), cv2.FONT_HERSHEY_SIMPLEX, .4, (120,) * 3, 1, cv2.LINE_AA)
    assert not onnx.blank(faint)


def test_pages_caught_in_cycles_are_freed():
    """The server grew by 30 MB with each page, because nothing collected them in time."""
    import gc
    import weakref
    from ocr.engines import onnx

    class Page:
        pass
    gc.disable()
    try:
        page = Page()
        page.itself, seen = page, weakref.ref(page)
        del page
        assert seen() is not None
        onnx.give_back()
        assert seen() is None
    finally:
        gc.enable()
