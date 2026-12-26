"""Hard camera pictures, end to end with real PaddleOCR.

The scenes are simulated photographs (tilt, curve, glare, shadow, noise, rough surfaces), so the
same picture with the new wording can be rendered and compared.
"""
import difflib

import numpy as np
import pytest

import photos
from ocr import geometry as geo
from ocr import registry
from ocr.typography import refine
from ocr.documents import png
from test_visual import compare

# Lowest acceptable likeness. Wood grain can not be compared pixel by pixel, hence the low one.
CASES = {"sign": ("left", .69), "jar": ("center", .85), "shadow": ("left", .89),
         "night": ("center", .80), "crumpled": ("left", .95)}


@pytest.mark.parametrize("name", CASES)
def test_edit_in_a_photo(store, name):
    align, floor = CASES[name]
    registry.override("ocr", None)
    scene = photos.make(name)
    _, old, new, family = photos.SCENES[name]
    doc = store.create(png(scene.image), name + ".png")
    alike = lambda r: difflib.SequenceMatcher(None, r["text"], old).ratio()
    region = max((r for r in doc.regions(0) if r["level"] == "line"), key=alike)
    assert region["text"] == old

    typography = doc.typography(0, region["id"])
    ranked = [m["font"]["family"] for m in typography["matches"]]
    style = {**typography["style"], "align": align}
    before = doc.original(0)
    doc.edit(0, region["id"], new, None, style)
    after = doc.current(0)
    changed = (after != before).any(2)
    rows, cols = np.flatnonzero(changed.any(1)), np.flatnonzero(changed.any(0))
    line = geo.bbox(np.array(region["quad"]), after.shape, 10)
    box = (min(line[0], cols[0]), min(line[1], rows[0]), max(line[2], cols[-1]), max(line[3], rows[-1]))
    score, drift = compare(after, photos.ideal(name), box)
    print(f"\n{name}: likeness {score:.3f}, shift {drift:.3f}, fonts {ranked}")
    assert ranked[0] == family
    assert score >= floor
    # The edit stays on its line.
    height = geo.size(np.array(region["quad"]))[1]
    assert rows[0] > line[1] - height and rows[-1] < line[3] + height


@pytest.mark.parametrize("bottom", range(340, 372, 4))
def test_loose_box_on_a_dark_table(bottom):
    """The table behind the page must not be taken for paper, whatever the detector's margin."""
    image = photos.make("shadow").image
    page, *_ = refine(image, np.array([[111., 154], [1218, 130], [1223, bottom], [116, bottom + 24]]))
    assert np.allclose([page[:, 0].min(), page[:, 0].max(), page[:, 1].min(), page[:, 1].max()],
                       [154, 1188, 181, 335], atol=8)
