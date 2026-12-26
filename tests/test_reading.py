"""Reading a page: pages without text, and staying usable while reading."""
import threading

import numpy as np

from ocr import documents, registry
from ocr.engines.paddle import PaddleEngine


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
