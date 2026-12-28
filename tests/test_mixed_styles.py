"""Lines that mix weights, the case that used to come out in the wrong font.

A label in bold followed by its value in regular is the commonest line on a form. The editor once
chose a single style for the whole line, so a changed word took the wrong family, weight and size
and the words after it were overprinted.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from ocr import documents, registry
from ocr.interfaces import OcrLine

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import pages                                                                    # noqa: E402


@pytest.fixture
def breakfast(store):
    """A scanned timetable with the line "Breakfast: 07:30 to 09:15"."""
    page = pages.make("dev", 0)

    class Truth:
        name = "truth"

        def read(self, image):
            grow = np.array([[-2, -2], [2, -2], [2, 2], [-2, 2]])
            return [OcrLine(line.text, .97, line.quad + grow) for line in page.lines]
    registry.override("ocr", Truth())
    doc = store.create(documents.png(page.image), "timetable.png")
    line = next(item for item in page.lines if "Breakfast" in item.text)
    regions = {r["level"]: r for r in doc.regions(0) if "Breakfast" in r["text"]}
    yield doc, line, regions
    registry.override("ocr", None)


def ink(image, quad, x0=0, x1=None):
    top, bottom = int(quad[:, 1].min()), int(quad[:, 1].max())
    band = image[top:bottom, x0:x1].astype(float).mean(2)
    return np.clip(band.max() - band, 0, None)


@pytest.mark.parametrize("level", ["line", "word"])
def test_the_printed_font_is_recognised(breakfast, level):
    doc, line, regions = breakfast
    found = doc.typography(0, regions[level]["id"])
    truth = next(w for w in line.words if "Breakfast" in w.text)
    word = next(w for w in found["words"] if "Breakfast" in w["text"])
    assert word["font"]["family"] == truth.face.family
    assert abs(word["font"]["weight"] - truth.face.weight) <= 100
    assert found["sure"]
    assert found["style"]["size"] == pytest.approx(truth.size, rel=.03)


def test_each_word_of_a_line_keeps_its_own_weight(breakfast):
    doc, line, regions = breakfast
    found = doc.typography(0, regions["line"]["id"])
    assert len({w.face.weight for w in line.words}) > 1                 # The premise
    assert found["mixed"]
    for seen, truth in zip(found["words"], line.words, strict=True):
        assert abs(seen["font"]["weight"] - truth.face.weight) <= 100, truth.text


def test_changing_the_label_leaves_the_value_as_printed(breakfast):
    doc, line, regions = breakfast
    before = doc.original(0).copy()
    text = regions["line"]["text"].replace("Breakfast", "Brunch")
    doc.edit(0, regions["line"]["id"], text)
    after = doc.current(0)
    value = line.words[-1]
    old = ink(before, line.quad, int(value.quad[0][0]) - 2, int(value.quad[1][0]) + 2)
    now = ink(after, line.quad)
    # The last word may move with the label, but must look as it did.
    spot = cv2.matchTemplate(np.pad(now, 4).astype(np.float32), old.astype(np.float32),
                             cv2.TM_CCOEFF_NORMED)
    assert spot.max() > .97


def test_a_longer_word_pushes_the_rest_of_the_line(breakfast):
    """Editing one word used to print over the next one."""
    doc, line, regions = breakfast
    word = regions["word"]
    text = word["text"].replace("Breakfast", "Afternoon refreshments")
    total = ink(doc.original(0), line.quad).sum()
    doc.edit(0, word["id"], text)
    after = ink(doc.current(0), line.quad)
    assert after.sum() > 1.3 * total                                   # Nothing was covered


def test_shortening_an_edit_leaves_no_old_ink(breakfast):
    doc, line, regions = breakfast
    rid, text = regions["line"]["id"], regions["line"]["text"]
    doc.edit(0, rid, text + " and again until late")
    patch = doc.preview(0, rid, text, None, None)
    shown = doc.current(0).copy()
    h, w = patch.pixels.shape[:2]
    shown[patch.y:patch.y + h, patch.x:patch.x + w] = patch.pixels
    right = int(line.quad[:, 0].max()) + 12
    assert np.abs(shown[:, right:].astype(int) - doc.original(0)[:, right:])[
        int(line.quad[:, 1].min()):int(line.quad[:, 1].max())].max() < 60


def test_two_processes_can_build_the_font_cache_at_once(tmp_path):
    """They used to share one temporary file, and the slower one crashed."""
    import subprocess
    root = Path(__file__).resolve().parent.parent
    code = ("from ocr import catalog as c; c.font_dirs = lambda: []; "
            "print(len(c.catalog.ensure().fonts))")
    env = {"GLYPHEDIT_DATA": str(tmp_path), "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1"}
    runs = [subprocess.Popen([sys.executable, "-W", "ignore", "-c", code], cwd=root, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
    results = [run.communicate(timeout=600) for run in runs]
    assert all(run.returncode == 0 for run in runs), results[0][1] + results[1][1]
    assert results[0][0] == results[1][0]
