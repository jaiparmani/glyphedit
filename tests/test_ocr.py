"""Real PaddleOCR, end to end. Slower than the other files: about ten seconds a page."""
import difflib

import pytest

from ocr import registry, samples
from ocr.documents import png


@pytest.mark.parametrize("name", ["clipping", "poster", "magazine", "notice", "sideways"])
def test_reads_the_page(store, name):
    registry.override("ocr", None)
    sample = samples.make(name)
    doc = store.create(png(sample.image), name + ".png")
    lines = [r["text"] for r in doc.regions(0) if r["level"] == "line"]
    for item in sample.truth:
        best = max(difflib.SequenceMatcher(None, item.text, t).ratio() for t in lines)
        assert best > .97, item.text
    assert len(lines) == len(sample.truth)
