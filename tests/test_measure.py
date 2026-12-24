"""Measurements compared with the known truth of the synthetic pages."""
import numpy as np
import pytest

from ocr import geometry as geo
from ocr import samples, sensitive, typography
from ocr.catalog import catalog

from conftest import find

FAMILY = {"playfairdisplay": "Playfair Display", "librefranklin": "Libre Franklin",
          "ptserif": "PT Serif", "anton": "Anton", "oswald": "Oswald", "lora": "Lora",
          "abrilfatface": "Abril Fatface", "dmserifdisplay": "DM Serif Display",
          "zillaslab": "Zilla Slab"}
CASES = [("clipping", "Old Lighthouse"), ("clipping", "Volunteers"), ("clipping", "The lighthouse"),
         ("clipping", "Ferry Times"), ("poster", "SUMMER"), ("poster", "OPEN AIR"),
         ("poster", "Friday"), ("poster", "Riverside"), ("magazine", "Into"),
         ("magazine", "A three"), ("sideways", "Old Lighthouse"), ("notice", "Entry")]


@pytest.mark.parametrize("name,start", CASES)
def test_font_size_and_colour(open_sample, name, start):
    doc = open_sample(name)
    truth = next(t for t in samples.make(name).truth if t.text.startswith(start))
    found = doc.typography(0, find(doc, start)["id"])
    assert len(found["matches"]) == 5
    assert len({m["font"]["family"] for m in found["matches"]}) == 5
    assert found["matches"][0]["font"]["family"] == FAMILY[truth.family]
    if name != "notice":                       # Perspective changes the size across the page
        assert found["style"]["size"] == pytest.approx(truth.size, rel=.03)
        colour = [int(found["style"]["color"][i:i+2], 16) for i in (1, 3, 5)]
        assert np.abs(np.array(colour) - truth.color).max() < 22


def test_weight_and_spacing(open_sample):
    doc = open_sample("poster")
    spaced = doc.typography(0, find(doc, "OPEN AIR")["id"])
    assert spaced["style"]["letter_spacing"] == pytest.approx(6, abs=1)
    doc = open_sample("clipping")
    assert doc.typography(0, find(doc, "Old Lighthouse")["id"])["matches"][0]["font"]["weight"] == 700
    body = doc.typography(0, find(doc, "The lighthouse", "paragraph")["id"])["style"]
    assert body["line_height"] == pytest.approx(32, abs=.4)


@pytest.mark.parametrize("name", ["clipping", "poster", "magazine", "notice", "sideways"])
def test_lines_words_and_boxes(open_sample, name):
    doc = open_sample(name)
    lines = [r for r in doc.regions(0) if r["level"] == "line"]
    words = [r for r in doc.regions(0) if r["level"] == "word"]
    truth = samples.make(name).truth
    assert sorted(r["text"] for r in lines) == sorted(t.text for t in truth)
    assert len(words) == sum(len(t.text.split()) for t in truth)
    errors = []
    for item in truth:
        line = next(r for r in lines if r["text"] == item.text)
        errors.append(np.abs(np.array(line["quad"]) - item.quad).max())
        assert 0 <= line["confidence"] <= 1
    assert np.median(errors) < 7


def test_paragraphs(open_sample):
    doc = open_sample("clipping")
    column = find(doc, "The lighthouse", "paragraph")
    assert column["align"] == "justify"
    assert column["text"].count("\n") == 11
    assert find(doc, "Old Lighthouse", "paragraph")["text"].endswith("Its Doors to Visitors")


def test_orientation(open_sample):
    line = find(open_sample("sideways"), "Old Lighthouse")
    assert line["angle"] == pytest.approx(-90, abs=.3)


def test_perspective_is_found_only_when_present(open_sample):
    notice = find(open_sample("notice"), "Entry")
    q = np.array(notice["quad"])
    left, right = np.hypot(*(q[3] - q[0])), np.hypot(*(q[2] - q[1]))
    assert right > left * 1.05                 # Letters grow towards the camera
    flat = np.array(find(open_sample("clipping"), "Volunteers")["quad"])
    assert np.hypot(*(flat[3] - flat[0])) == pytest.approx(np.hypot(*(flat[2] - flat[1])), rel=.01)


def test_homography_round_trip():
    quad = np.array([[10, 20], [210, 40], [220, 120], [5, 90]], float)
    w, h = geo.size(quad)
    assert np.allclose(geo.project(geo.homography(quad), geo.rect(w, h)), quad, atol=1e-3)
    for bad in ([[0, 0], [10, 0], [0, 10], [10, 10]], [[0, 0], [0, 0], [0, 0], [0, 0]]):
        with pytest.raises(ValueError):
            geo.as_quad(bad)


def test_missing_spaces_are_restored():
    sample = samples.make("poster")
    item = next(t for t in sample.truth if t.text.startswith("Friday"))
    line = typography.measure(sample.image, item.quad, "Friday18July")
    font = catalog.ensure().metrics[0, :, 0]
    from ocr.catalog import CHARS
    assert typography.restore_spaces(line, dict(zip(CHARS, font))) == "Friday 18 July"


def test_sensitive_documents_are_declined():
    assert sensitive.check(["PASSPORT", "Surname", "Given names", "Date of birth"])
    assert sensitive.check(["P<GBRSMITH<<ANNA<<<<<<<<<<<<<<<<<<<<<<<<<<<<"])
    assert sensitive.check(["Statement period", "Account number", "Sort code", "Closing balance"])
    news = ["The minister said passport queues had grown and that every driving licence would",
            "be renewed online, while the date of birth field on the form would be removed."]
    assert sensitive.check(news) is None
    for name in ("clipping", "poster", "magazine", "notice"):
        assert sensitive.check([t.text for t in samples.make(name).truth]) is None
