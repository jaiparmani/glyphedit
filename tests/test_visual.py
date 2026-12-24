"""Does an edit look printed? Each edited page is compared with the same page typeset afresh
with the new wording, and with a stored reference image."""
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from ocr import geometry as geo
from ocr import samples

from conftest import find

GOLDEN = Path(__file__).parent / "golden"
# sample, line start, replaced words, lowest acceptable likeness to the freshly typeset page
CASES = [
    ("clipping", "Old Lighthouse", ("Opens", "Closes"), .95),
    ("clipping", "Volunteers", ("nine years restoring", "four years repainting"), .93),
    ("clipping", "Ferry Times", ("Ferry Times Change", "Winter Boats Return"), .9),
    ("clipping", "Local schools", ("stories", "letters"), .92),
    ("poster", "SUMMER", ("SUMMER", "WINTER"), .93),
    ("poster", "Friday", ("Friday 18", "Sunday 27"), .94),
    ("poster", "OPEN AIR", ("CINEMA", "THEATRE"), .95),
    ("magazine", "Into", ("Quiet", "Silent"), .95),
    ("magazine", "A three", ("three", "seven"), .95),
    ("notice", "Village", ("Spring", "Autumn"), .85),
]


def similarity(a, b):
    """Mean structural similarity of two crops (1 is identical)."""
    a, b = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float64) for x in (a, b))
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a*a) - ma*ma, blur(b*b) - mb*mb, blur(a*b) - ma*mb
    c1, c2 = 6.5, 58.5
    return float((((2*ma*mb + c1) * (2*cov + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))).mean())


def typeset(name, old, new):
    """The same synthetic page, drawn with different wording. No new wording leaves it out."""
    draw = samples.Sheet.text
    column = samples.Sheet.column

    def text(self, x, y, value, *args, **kwargs):
        if value == old and not new:
            return None
        return draw(self, x, y, value.replace(old, new), *args, **kwargs)

    def lines(self, x, y, width, rows, *args, **kwargs):
        return column(self, x, y, width, [r.replace(old, new, 1) for r in rows], *args, **kwargs)
    samples.Sheet.text, samples.Sheet.column = text, lines
    try:
        return samples.SAMPLES[name][1]().image
    finally:
        samples.Sheet.text, samples.Sheet.column = draw, column


def compare(edited, ideal, box):
    """Compare in windows about two letters wide, each at its own best offset.

    Returns the mean likeness of the letters and the largest position error as a share of the
    line height, so a wrong shape and a wrong position are both reported.
    """
    x0, y0, x1, y1 = box
    height = y1 - y0
    reach, step = max(3, int(height * .16)), int(height * 1.5)
    gray = lambda m: cv2.GaussianBlur(cv2.cvtColor(m, cv2.COLOR_RGB2GRAY), (0, 0), .8)
    a, b = gray(edited), gray(ideal)
    scores, shifts = [], []
    for left in range(x0, max(x0 + 1, x1 - step // 2), step):
        part = a[y0:y1, left:min(left + step, x1)]
        if part.std() < 12:                    # Nothing printed here
            continue
        top, start = max(0, y0 - reach), max(0, left - reach)
        area = b[top:y1 + reach, start:left + part.shape[1] + reach]
        found = cv2.matchTemplate(area, part, cv2.TM_CCOEFF_NORMED)
        _, _, _, (dx, dy) = cv2.minMaxLoc(found)
        match = area[dy:dy + part.shape[0], dx:dx + part.shape[1]]
        scores.append(similarity(*(cv2.cvtColor(m, cv2.COLOR_GRAY2RGB) for m in (part, match))))
        shifts.append(max(abs(start + dx - left), abs(top + dy - y0)) / height)
    return float(np.mean(scores)), float(np.max(shifts))


@pytest.mark.parametrize("name,start,change,floor", CASES, ids=[f"{c[0]}-{c[1]}" for c in CASES])
def test_edit_matches_a_fresh_print(open_sample, request, name, start, change, floor):
    doc = open_sample(name)
    region = find(doc, start)
    text = region["text"].replace(*change)
    assert text != region["text"]
    before = doc.original(0)
    style = doc.typography(0, region["id"])["style"]
    if name == "poster":                       # The poster is a centred layout
        style["align"] = "center"
    doc.edit(0, region["id"], text, None, style)
    after = doc.current(0)

    changed = np.flatnonzero((after != before).any(2).any(0)), \
        np.flatnonzero((after != before).any(2).any(1))
    x0, y0, x1, y1 = geo.bbox(np.array(region["quad"]), before.shape, 8)
    assert changed[1].min() >= y0 - 4 and changed[1].max() <= y1 + 4   # Other lines untouched
    x0, x1 = min(x0, int(changed[0].min()) - 6), max(x1, int(changed[0].max()) + 6)
    box = (max(4, x0), max(4, y0), min(before.shape[1] - 4, x1), y1)

    ideal = typeset(name, *change)
    score, drift = compare(after, ideal, box)
    print(f"\n{name} {start}: likeness {score:.3f}, largest shift {drift:.3f} of line height")
    assert score >= floor
    assert drift <= .15

    crop = after[box[1]:box[3], box[0]:box[2]]
    path = GOLDEN / f"{name}-{start.split()[0].lower()}.png"
    if request.config.getoption("--update-golden"):
        GOLDEN.mkdir(exist_ok=True)
        Image.fromarray(crop).save(path, optimize=True)
        return
    stored = np.asarray(Image.open(path).convert("RGB"))
    assert stored.shape == crop.shape
    assert similarity(stored, crop) > .985, f"{path.name} changed. Review, then --update-golden."


@pytest.mark.parametrize("name", ["clipping", "poster", "magazine"])
def test_erased_text_leaves_only_background(open_sample, name):
    """Removing text should leave the page as if it was never printed there."""
    start = {"clipping": "Old Lighthouse", "poster": "Friday", "magazine": "Into"}[name]
    doc = open_sample(name)
    region = find(doc, start)
    doc.edit(0, region["id"], "")
    after = doc.current(0)
    ideal = typeset(name, region["text"], "")
    x0, y0, x1, y1 = geo.bbox(np.array(region["quad"]), after.shape)
    a, b = after[y0:y1, x0:x1].astype(float), ideal[y0:y1, x0:x1].astype(float)
    soft = lambda m: cv2.GaussianBlur(m, (0, 0), 3)
    assert np.percentile(np.abs(soft(a) - soft(b)), 95) < {"magazine": 22}.get(name, 4)
    if name != "magazine":                     # Paper grain is reproduced, not smeared flat
        rough = lambda m: (m - soft(m)).std()
        assert .7 < rough(a) / rough(b) < 1.35


def test_custom_typeface_uses_the_printed_letters(open_sample, monkeypatch):
    """A headline font missing from every catalogue still yields its own letters."""
    from ocr.catalog import catalog
    catalog.ensure()
    monkeypatch.setattr(catalog, "fonts",
                        [f for f in catalog.fonts if "Playfair" not in f.family])
    doc = open_sample("clipping")
    region = find(doc, "Old Lighthouse")
    style = doc.typography(0, region["id"])["style"]
    text = "Old Lighthouse Closes".replace("Closes", "Opened")
    printed = doc.preview(0, region["id"], text, None, style)
    drawn = doc.preview(0, region["id"], text, None, {**style, "reuse": False})
    assert printed.reused > .95
    assert drawn.reused == 0
    ideal = typeset("clipping", "Opens", "Opened")
    box = (*geo.bbox(np.array(region["quad"]), ideal.shape, 6),)

    def score(patch):
        page = doc.original(0).copy()
        h, w = patch.pixels.shape[:2]
        page[patch.y:patch.y+h, patch.x:patch.x+w] = patch.pixels
        return compare(page, ideal, box)[0]
    a, b = score(printed), score(drawn)
    print(f"\ncustom typeface: printed letters {a:.3f}, nearest font {b:.3f}")
    assert a > b + .05
