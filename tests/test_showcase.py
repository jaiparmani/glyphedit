"""The hard pages of the showcase, edited with known text so the tests do not need the recogniser."""
import sys
from pathlib import Path

import numpy as np
import pytest

from ocr import documents, registry
from ocr.interfaces import OcrLine
from test_visual import compare

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "showcase"))
import scenes                                                                   # noqa: E402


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


def test_a_speck_beside_a_word_does_not_narrow_the_gap(opened):
    """Dirt touching the comma of the old word was taken for part of it."""
    doc = opened(scenes.photocopy())
    line = next(r for r in doc.regions(0) if "lighthouse" in r["text"] and r["level"] == "line")
    doc.typography(0, line["id"])
    doc.edit(0, line["id"], line["text"].replace("lighthouse", "boathouse"))
    after, before = doc.current(0), doc.original(0)
    rows, cols = (np.flatnonzero((after != before).any(2).any(k)) for k in (1, 0))
    score, _ = compare(after, scenes.photocopy("boathouse").image,
                       (cols[0], rows[0], cols[-1], rows[-1]))
    assert score > .93


def test_pictures_on_a_crooked_scan_keep_its_angle(opened):
    doc = opened(scenes.magazine())
    photo = max(doc.objects.list(0), key=lambda o: np.ptp(np.array(o.quad)[:, 0]))
    want = np.array([[124, 586], [1113, 558], [1128, 1101], [139, 1128]])
    assert np.abs(np.array(photo.quad) - want).max() < 5


def test_the_pale_foot_of_a_drawing_belongs_to_it(opened):
    doc = opened(scenes.magazine())
    drawing = min(doc.objects.list(0), key=lambda o: np.ptp(np.array(o.quad)[:, 0]))
    low, high = np.min(drawing.quad, 0), np.max(drawing.quad, 0)
    assert np.abs(np.array([*low, *high]) - [748, 297, 1082, 538]).max() < 6


def test_letters_a_pdf_lacks_are_offered_in_the_full_font(store):
    """Most PDFs embed only the letters they used. New ones used to be refused outright."""
    import pypdfium2
    from ocr.export import export
    from ocr.standin import NeedsFont
    doc = store.create(scenes.brochure(), "coves.pdf")
    heading = next(r for r in doc.regions(0) if r["text"].startswith("Eleven"))
    with pytest.raises(NeedsFont) as asked:
        doc.edit(0, heading["id"], "Twelve quiet coves")
    assert asked.value.extra["letters"] == ["T", "w"]
    assert asked.value.extra["font"]["family"] == "Crimson Text" and asked.value.extra["font"]["same"]
    assert not doc.public()["can_undo"], "Nothing may change before the person agrees"
    doc.edit(0, heading["id"], "Twelve quiet coves", stand_in=True)
    file = export(doc, "pdf", 0, 95, False)[0]
    page = pypdfium2.PdfDocument(file)[0]
    assert "Twelve quiet coves" in page.get_textpage().get_text_range()
    draw = lambda data: np.asarray(pypdfium2.PdfDocument(data)[0].render(scale=2).to_pil().convert("RGB"),
                                   float)
    assert np.abs(draw(file) - draw(scenes.brochure("Twelve quiet coves"))).mean() < 1
    # The line can be edited again, now that it has its letters.
    again = next(r for r in doc.regions(0) if r["text"].startswith("Twelve"))
    doc.edit(0, again["id"], "Twelve quiet waves", stand_in=True)
    assert any(r["text"] == "Twelve quiet waves" for r in doc.regions(0))
