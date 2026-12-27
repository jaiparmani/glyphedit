"""New ink must look like the print around it: stamps, wear, screenshots, compression."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from ocr import documents, registry, typography
from ocr.interfaces import OcrLine
from ocr.samples import Sample, Sheet

SERIF = "ptserif/PT_Serif-Web-Regular.ttf"
LINES = ("The harbour was quiet when", "we walked past the market and", "counted eleven small boats",
         "waiting for the evening tide")


@pytest.fixture
def opened(store):
    def make(sample):
        class Truth:
            name = "truth"

            def read(self, image):
                return [OcrLine(t.text, .97, np.array(t.quad)) for t in sample.truth]
        registry.override("ocr", Truth())
        return store.create(documents.png(sample.image), "page.png")
    yield make
    registry.override("ocr", None)


def page(size=32, ink=(38, 34, 36), paper=(238, 234, 224), lines=LINES, font=SERIF):
    sheet = Sheet(int(size * 18), int(size * 9), paper)
    for i, line in enumerate(lines):
        sheet.text(size * 1.5, int(size * (2 + 1.8 * i)), line, font, size, ink)
    return sheet


def line_of(doc, words):
    return next(r for r in doc.regions(0) if r["level"] == "line" and words in r["text"])


def stamped(amount="1,250.00", colour=(40, 70, 170)):
    sheet = page(36, lines=("Invoice of the third quarter", f"Owing: {amount} pounds", "Please pay this month"))
    y, x = np.mgrid[0:sheet.base.shape[0], 0:sheet.base.shape[1]].astype(np.float32)
    ring = np.abs(np.hypot((x - 250) / 120, (y - 128) / 60) - 1) * 60
    ink = np.clip(3.4 - ring, 0, 1)[..., None] * .85
    sheet.base *= 1 - ink + ink * np.float32(colour) / 255
    return sheet.finish(.6, 1.5)


@pytest.mark.parametrize("colour", [(40, 70, 170), (200, 40, 50)])
def test_a_stamp_over_an_amount_is_not_text(opened, colour):
    before, ideal = stamped(colour=colour), stamped("3,480.00", colour)
    doc = opened(before)
    line = line_of(doc, "Owing")
    doc.edit(0, line["id"], line["text"].replace("1,250.00", "3,480.00"))
    after = doc.current(0)
    assert np.abs(cv2.blur(after, (3, 3)).astype(float) - cv2.blur(ideal.image, (3, 3))).mean() < 1.6
    tint = lambda m: np.abs(m[..., 0].astype(float) - m[..., 2]) > 45
    assert .8 < tint(after).sum() / tint(ideal.image).sum() < 1.15, "The stamp stays"


def test_coloured_words_are_still_text():
    sheet = page(36, lines=("Total:",))
    sheet.text(190, 72, "45.00 due", SERIF, 36, (190, 30, 40))
    assert typography.second_ink(sheet.finish(.6, 2).image[30:92, 40:420]) is None
