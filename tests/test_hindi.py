"""Hindi lines: choosing the script, shaping, matching, editing and exporting."""
import sys
from pathlib import Path

import numpy as np
import pymupdf as pdf
import pytest

from ocr import documents, registry, sensitive, shaping
from ocr import geometry as geo
from ocr.catalog import FOR_HINDI, catalog
from ocr.engines import hindi, onnx
from ocr.interfaces import OcrLine

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import pages

QUAD = np.array([[10., 10], [210, 10], [210, 40], [10, 40]])
PAPER = np.full((60, 240, 3), 255, np.uint8)


def letters(text, sure):
    return [(c, sure, (i + .5) / len(text)) for i, c in enumerate(text)]


def answer(work, readings):
    """Drive a generator with fixed readings: {recogniser: (text, certainty)}."""
    reply = None
    while True:
        try:
            name, _ = work.send(reply)
        except StopIteration as done:
            return done.value
        text, sure = readings[name]
        reply = text, sure, letters(text, sure)


def test_a_line_is_hindi_only_where_devanagari_was_found():
    line = OcrLine("Weekend", .98, QUAD)
    kept = answer(hindi.pick(PAPER, [line]), {"hindi": ("Weekend", .99), "rec": ("", 0)})
    assert [v.text for v in kept] == ["Weekend"]
    read = answer(hindi.pick(PAPER, [OcrLine("", .3, QUAD)]), {"hindi": ("सप्ताह योजना", .97), "rec": ("", 0)})
    assert [v.text for v in read] == ["सप्ताह योजना"]


def test_doubtful_hindi_is_marked_or_left_alone():
    read = lambda sure: answer(hindi.pick(PAPER, [OcrLine("x", .3, QUAD)]),
                               {"hindi": ("योजना", sure), "rec": ("", 0)})[0]
    assert read(.85).confidence <= hindi.UNSURE and shaping.shaped(read(.85).text)
    assert read(.5).text == "x"
    upside_down = answer(hindi.pick(PAPER, [OcrLine("x", .3, QUAD)]),
                         {"hindi": ("aejjos with sasinos aauप", .62), "rec": ("", 0)})[0]
    assert upside_down.text == "x"


def test_a_second_reading_never_changes_the_value_of_a_number():
    assert hindi._better("४५", .6, "45", .99)
    assert not hindi._better("४५", .6, "44", .99)
    assert not hindi._better("२०", .6, "20", .99)          # Looks alike in both scripts
    assert not hindi._better("shuttle", .9, "shutt", .99)  # Shorter
    assert not hindi._better("shuttle", .9, "shutfle", .8)  # Less sure


def test_faint_detections_count_only_as_clear_hindi():
    faint = lambda text, sure: answer(hindi.only(PAPER, [OcrLine("", 0, QUAD)]),
                                      {"hindi": (text, sure), "rec": ("", 0)})
    assert len(faint("स्वागत", .97)) == 1
    assert not faint("स्वागत", .85) and not faint("Welcome", .99)


def test_letters_are_joined_and_signs_stay_with_them():
    assert shaping.clusters("हिंदी") == ["हिं", "दी"]
    font = catalog.hindi()
    names, pens = shaping.glyphs("क्षि", font)
    assert len(names) < len("क्षि")                        # A conjunct, not four letters in a row
    assert not shaping.missing("क्षि", font) and shaping.missing("漢", font)
    ink, _, _ = shaping.draw("प्रस्थान", font, 40)
    assert ink.max() > .9


def test_english_text_is_offered_the_same_fonts_as_before():
    assert not {f.family for f in catalog.offered()} & set(FOR_HINDI)
    assert {f.family for f in catalog.offered(True)} >= set(FOR_HINDI)


def test_hindi_official_records_are_declined():
    assert sensitive.check(["भारत सरकार", "जन्म तिथि: 01/01/1990", "लिंग: पुरुष", "आधार"])
    assert sensitive.check(["खाता संख्या", "शाखा का नाम", "शेष राशि", "खाता धारक"])
    assert sensitive.check(["जन्म प्रमाण पत्र", "पंजीकरण संख्या", "रजिस्ट्रार"])
    words = pages.TEXT["hindi-dev"]
    assert sensitive.check([*words["labels"], *words["values"], *words["prose"], *words["titles"]]) is None


@pytest.fixture
def page(store):
    made = pages.make("hindi-dev", 9)

    class Truth:
        name = "truth"

        def read(self, image):
            return [OcrLine(v.text, .97, geo.sub_quad(v.quad, -2, -2, geo.size(v.quad)[0] + 2,
                                                      geo.size(v.quad)[1] + 2)) for v in made.lines]

    registry.override("ocr", Truth())
    yield made, store.create(documents.png(made.image), "hindi.png")
    registry.override("ocr", None)


def test_reading_the_layout_adds_no_spaces(page):
    """A danda has white before it, which is not a space between words."""
    made, doc = page
    found = {r["text"] for r in doc.regions(0) if r["level"] == "line"}
    assert any("।" in v.text for v in made.lines)
    assert {v.text for v in made.lines} <= found


def test_edit_looks_like_a_fresh_print(page):
    made, doc = page
    line = next(v for v in made.lines if v.text.startswith("नाश्ता"))
    region = next(r for r in doc.regions(0) if r["level"] == "line" and r["text"] == line.text)
    model = doc.model(0, region["id"])
    assert model.matches[0].font.family == "Martel"
    new = line.text.replace("नाश्ता", "व्यंजन")
    drawn = doc.preview(0, region["id"], new, None, None)
    fresh = pages.make("hindi-dev", 9, ("नाश्ता", "व्यंजन")).image
    h, w = drawn.pixels.shape[:2]
    a = drawn.pixels.astype(float).mean(2)
    b = fresh[drawn.y:drawn.y+h, drawn.x:drawn.x+w].astype(float).mean(2)
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > .9


def test_a_font_without_the_letters_is_refused(page):
    from dataclasses import asdict, replace
    made, doc = page
    region = next(r for r in doc.regions(0) if r["level"] == "line" and shaping.shaped(r["text"]))
    model = doc.model(0, region["id"])
    latin = next(f for f in catalog.offered() if not f.devanagari)
    with pytest.raises(ValueError, match="Choose another font"):
        doc.preview(0, region["id"], "योजना", None, asdict(replace(model.style, font_id=latin.id)))


def test_exported_hindi_can_be_searched(page):
    from ocr.export import export
    made, doc = page
    doc.regions(0)
    data = export(doc, "pdf", 0, 90, False)[0]
    text = pdf.open(stream=data)[0].get_text()
    assert next(v.text for v in made.lines if v.text.startswith("नाश्ता")).split()[0] in text


@pytest.mark.skipif(not (onnx.MODELS / "hindi.onnx").exists(), reason="the models are not here")
def test_a_real_page_is_read():
    made = pages.make("hindi-dev", 9)
    found = {v.text for v in onnx.OnnxEngine().read(made.image)}
    assert len(found & {v.text for v in made.lines}) >= len(made.lines) - 1


def test_found_titles_leave_the_order_of_other_lines_alone():
    at = lambda text, y: OcrLine(text, 1, QUAD + [0, y])
    lines = hindi.insert([at("left", 50), at("left 2", 90), at("right", 50)], [at("title", 0), at("end", 200)])
    assert [v.text for v in lines] == ["title", "left", "left 2", "right", "end"]


def test_the_server_keeps_only_the_models_in_use(monkeypatch):
    monkeypatch.setattr(onnx, "HOSTED", True)
    monkeypatch.setattr(onnx, "session", lambda name, options=None: name)
    engine = onnx.OnnxEngine()
    assert set(engine.load(("det",))) == {"det"}
    assert set(engine.load(("ori", "rec", "hindi"))) == {"ori", "rec", "hindi"}
