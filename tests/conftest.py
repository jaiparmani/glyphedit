import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# Keep test documents out of the user's data, but share the slow-to-build font cache.
_data = Path(os.environ.setdefault("GLYPHEDIT_DATA", tempfile.mkdtemp(prefix="glyphedit-")))
# Measuring every font takes minutes, so start from the copy the app keeps. It is checked against
# the installed fonts and rebuilt if anything differs.
if not (_data / "cache").exists() and (ROOT / ".data" / "cache").exists():
    shutil.copytree(ROOT / ".data" / "cache", _data / "cache")

import numpy as np
import pytest

from ocr import documents, registry, samples
from ocr.interfaces import OcrLine


class TruthOcr:
    """Stands in for OCR: true text with boxes as loose as a real detector's."""
    name = "truth"
    pages = {}

    def read(self, image):
        for name in ("clipping", "poster", "magazine", "notice", "sideways"):
            sample = samples.make(name)
            if sample.image.shape == image.shape and np.array_equal(sample.image, image):
                break
        else:
            return []
        rng = np.random.default_rng(3)
        lines = []
        for item in sample.truth:
            centre = item.quad.mean(0)
            height = np.hypot(*(item.quad[3] - item.quad[0]))
            loose = centre + (item.quad - centre) * (1 + 3 / np.abs(item.quad - centre).max())
            lines.append(OcrLine(item.text, .97, loose + rng.normal(size=(4, 2)) * height * .02))
        return lines


def pytest_addoption(parser):
    parser.addoption("--update-golden", action="store_true", help="Rewrite the reference images")


@pytest.fixture(scope="session")
def store(tmp_path_factory):
    documents.store.root = tmp_path_factory.mktemp("documents")
    return documents.store


@pytest.fixture
def truth_ocr():
    registry.override("ocr", TruthOcr())
    yield
    registry.override("ocr", None)


@pytest.fixture
def open_sample(store, truth_ocr):
    def make(name):
        return store.create(documents.png(samples.make(name).image), name + ".png")
    return make


def find(doc, start, level="line"):
    return next(r for r in doc.regions(0) if r["level"] == level and r["text"].startswith(start))
