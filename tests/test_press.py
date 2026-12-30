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


def edited(opened, sample, old="market", new="station"):
    doc = opened(sample)
    line = line_of(doc, old)
    before = doc.current(0)
    doc.edit(0, line["id"], line["text"].replace(old, new))
    return doc, before, doc.current(0)


def lines_with(word):
    return tuple(line.replace("market", word) for line in LINES)


@pytest.mark.parametrize("ink,paper", [((30, 30, 32), (255, 255, 255)), ((226, 228, 232), (30, 32, 36))])
def test_a_screenshot_gets_no_noise(opened, ink, paper):
    clean = lambda word: page(22, ink, paper, lines_with(word), "opensans/OpenSans[wdth,wght].ttf")
    image = lambda sheet: Sample(np.round(sheet.base).clip(0, 255).astype(np.uint8), sheet.truth)
    _, _, after = edited(opened, image(clean("market")))
    luma = after.astype(float) @ (.299, .587, .114)
    ends = sorted((np.dot(ink, (.299, .587, .114)), np.dot(paper, (.299, .587, .114))))
    assert ends[0] - 4 < luma.min() and luma.max() < ends[1] + 4, "No halo and nothing darker than the ink"
    assert (after == paper).all(2).mean() > .985 * (image(clean("station")).image == paper).all(2).mean()


def damaged(word, seed=9):
    sheet = page(30, (20, 20, 22), (250, 250, 248), lines_with(word), "courierprime/CourierPrime-Regular.ttf")
    rng = np.random.default_rng(seed)
    soft = cv2.GaussianBlur(sheet.base[..., 0].astype(np.float32), (0, 0), .7)
    noise = cv2.GaussianBlur(rng.normal(size=soft.shape).astype(np.float32), (0, 0), 1)
    grey = np.clip((soft + noise / noise.std() * 46 - 128) * 2.6 + 128, 0, 255)
    grey = np.round(cv2.GaussianBlur(grey, (0, 0), .5)).astype(np.uint8)
    return Sample(np.repeat(grey[..., None], 3, 2), sheet.truth)


def test_a_broken_photocopy_stays_upright_and_black(opened):
    doc, before, after = edited(opened, damaged("market"))
    faces = {w.face.style for r in doc._model(0, line_of(doc, "station")["id"]).rows for w in r.words} \
        if hasattr(doc, "_model") else {"Regular"}
    assert not any("Italic" in f or "Bold" in f for f in faces)
    changed = (before != after).any(2)
    rows, cols = np.flatnonzero(changed.any(1)), np.flatnonzero(changed.any(0))
    new = after[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1, 0]
    assert np.percentile(new[new < 128], 25) < 45


def test_only_real_wear_is_copied():
    from ocr import press
    from ocr.engines.fontmatch import draw_tight
    from ocr.catalog import catalog
    font = next(f for f in catalog.ensure().fonts if f.family == "PT Serif" and f.style == "Regular")
    words = [np.pad(draw_tight(w, font, 44), 6).astype(np.float32) for w in ("harbour", "walked", "counted", "boats")]
    assert press.wear([(w, w) for w in words])[0] == 0
    assert press.wear([(np.roll(w, 3, 1) * .9, cv2.GaussianBlur(w, (0, 0), .6)) for w in words])[0] == 0
    worn = [w * press.holes(w.shape, .12, 2.2, (i,)) for i, w in enumerate(words)]
    assert .05 < press.wear(list(zip(worn, words)))[0] < .2


def compressed(image, quality):
    return cv2.imdecode(cv2.imencode(".jpg", image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1], 1)[..., ::-1].copy()


SCREEN, POSTER = "opensans/OpenSans[wdth,wght].ttf", "anton/Anton-Regular.ttf"


@pytest.mark.parametrize("size,ink,paper,font,quality", [
    (20, (200, 204, 212), (30, 32, 38), SCREEN, 70), (20, (30, 30, 32), (255, 255, 255), SCREEN, 75),
    (40, (250, 240, 226), (196, 34, 38), POSTER, 50), (40, (250, 240, 226), (196, 34, 38), POSTER, 85)])
def test_no_compression_marks_stay_where_a_longer_word_was(opened, size, ink, paper, font, quality):
    make = lambda word: page(size, ink, paper, lines_with(word), font)
    image = lambda sheet: Sample(compressed(np.round(sheet.base).clip(0, 255).astype(np.uint8), quality), sheet.truth)
    ideal = image(make("inn")).image
    _, before, after = edited(opened, image(make("market")), new="inn")
    clean = np.median(ideal.reshape(-1, 3), 0)
    inked = lambda m, reach: cv2.dilate((np.abs(m - clean).max(2) > 40).astype(np.uint8), np.ones((reach,) * 2, np.uint8)) > 0
    left = inked(before, 25) & ~inked(ideal, 41) & ~inked(after, 41)
    assert left.sum() > 300
    assert (np.abs(after[left] - clean).max(1) > 1).mean() < .005


def photographed(sheet, corners, size, blur=.5, grain=4, shade=.15, quality=80):
    """A page seen by a camera: a little turned, shaded to the right, soft, grainy and compressed."""
    from ocr import geometry
    h, w = sheet.base.shape[:2]
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(corners))
    out = cv2.warpPerspective(np.uint8(np.clip(sheet.base, 0, 255)), m, size, flags=cv2.INTER_AREA,
                              borderValue=(92, 74, 58)).astype(np.float32)
    y, x = np.mgrid[0:size[1], 0:size[0]].astype(np.float32)
    out = cv2.GaussianBlur(out, (0, 0), blur) * (1 - shade * x / size[0] - .5 * shade * y / size[1])[..., None]
    rng = np.random.default_rng(3)
    noise = rng.normal(size=(*out.shape[:2], 1)) + .3 * rng.normal(size=out.shape)
    noise = cv2.GaussianBlur(noise.astype(np.float32), (0, 0), .6)
    for t in sheet.truth:
        t.quad = geometry.project(m, t.quad)
    out = np.uint8(np.clip(np.round(out + noise / noise.std() * grain), 0, 255))
    return Sample(compressed(out, quality), sheet.truth)


def certificate(word):
    sheet = Sheet(748, 306, (236, 230, 214))
    for i, line in enumerate(lines_with(word)):
        sheet.text(51, int(34 * (2 + 1.8 * i)), line, "playfairdisplay/PlayfairDisplay[wght].ttf", 34, (40, 36, 44))
    return photographed(sheet, [[30, 40], [758, 18], [778, 336], [12, 316]], (808, 366))


def gaps(image, quad):
    """Widths of the white space between words of a line, from the page's pixels."""
    (x0, y0), (x1, y1) = np.int32(np.min(quad, 0)), np.int32(np.max(quad, 0)) + 1
    m = image[y0:y1, x0:x1].astype(np.float32) @ np.float32([.299, .587, .114])
    paper = cv2.GaussianBlur(cv2.dilate(m, np.ones((25, 25))), (0, 0), 9)
    ink = (cv2.GaussianBlur(paper - m, (0, 0), .7) > .35 * np.percentile(paper - m, 98)).any(0)
    at = np.flatnonzero(ink)
    return [int(g) for g in np.diff(at) if g > .16 * (y1 - y0)]


def test_gaps_beside_a_new_word_are_as_wide_as_the_others(opened):
    ideal = certificate("station")
    quad = next(t.quad for t in ideal.truth if "station" in t.text)
    _, _, after = edited(opened, certificate("market"))
    assert np.abs(np.subtract(gaps(after, quad)[-2:], gaps(ideal.image, quad)[-2:])).sum() <= 1


def test_words_that_move_along_stay_as_dark_in_uneven_light(opened):
    def sign(number):
        sheet = Sheet(968, 396, (236, 190, 40))
        for i, line in enumerate(("Open 9.30 to 17.45 daily", "Room 214 holds 60 seats", f"Call 5520 {number} to book",
                                  "Gate 3 closes at 21.00")):
            sheet.text(66, int(44 * (2 + 1.8 * i)), line, "oswald/Oswald[wght].ttf", 44, (28, 28, 30))
        return photographed(sheet, [[30, 100], [948, 20], [976, 426], [12, 330]], (1008, 446), 1.1, 6, .45, 78)
    ideal = sign("9264")
    quad = next(t.quad for t in ideal.truth if "9264" in t.text)
    _, _, after = edited(opened, sign("8137"), "8137", "9264")
    (x0, y0), (x1, y1) = np.int32(np.min(quad, 0)), np.int32(np.max(quad, 0)) + 1

    def darkest(m):                            # How dark the strokes of "book" are, the last word
        m = m[y0:y1, x0:x1+30].astype(np.float32) @ np.float32([.299, .587, .114])
        end = np.flatnonzero((cv2.GaussianBlur(m, (0, 0), 1) < 80).any(0)).max()
        return np.percentile(m[:, end-58:end+2], 5)
    assert abs(darkest(after) - darkest(ideal.image)) < 4


def test_no_tip_of_an_old_letter_stays_in_a_word_gap(opened):
    ideal = certificate("station").image
    _, before, after = edited(opened, certificate("market"))
    luma = lambda m: m.astype(np.float32) @ np.float32([.299, .587, .114])
    changed = np.argwhere((before != after).any(2))
    (y0, x0), (y1, x1) = changed.min(0), changed.max(0) + 1

    def dots(m):                               # Dark things in columns where the genuine print has only paper
        m = luma(m)[y0:y1, x0:x1]
        away = np.median(m) - m
        empty = cv2.dilate((np.median(ideal_) - ideal_ > 40).any(0).astype(np.uint8)[None], np.ones((1, 5)))[0] == 0
        assert empty.sum() > 8
        return away[:, empty].max()
    ideal_ = luma(ideal)[y0:y1, x0:x1]
    assert dots(after) < max(1.3 * dots(ideal), 30)


@pytest.mark.parametrize("rough", [.15, .28])
def test_rough_outlines_leave_no_dots_beside_letters(rough):
    from ocr import press
    from ocr.catalog import catalog
    from ocr.engines.fontmatch import draw_tight
    font = next(f for f in catalog.ensure().fonts if f.family == "PT Serif" and f.style == "Regular")
    word = cv2.GaussianBlur(np.pad(draw_tight("harbour", font, 40), 12).astype(np.float32), (0, 0), .5)
    for seed in range(4):
        made = press.copy(word, rough, .4, seed)
        paper = cv2.dilate((word > .05).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
        assert made[paper].max() < .1
        assert np.abs(made - press.copy(word, 0, .4, seed)).max() > .2, "Outlines are still rough"


def faxed(word, scale, how, blur=0.0, ink=20, paper=236):
    """Black and white in low resolution, enlarged for the screen."""
    sheet = page(34, (0, 0, 0), (255, 255, 255), lines_with(word))
    small = cv2.resize(sheet.base, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)[..., 0]
    small = (small + np.random.default_rng(2).normal(size=small.shape) * 18 > 128).astype(np.float32)
    big = cv2.resize(small, None, fx=scale, fy=scale, interpolation=how)
    big = np.clip(cv2.GaussianBlur(big, (0, 0), blur) if blur else big, 0, 1)
    for t in sheet.truth:
        t.quad = t.quad * scale / 2
    return Sample(np.repeat(np.uint8(np.round(ink + (paper - ink) * big))[..., None], 3, 2), sheet.truth)


@pytest.mark.parametrize("scale,how,blur", [(3, cv2.INTER_NEAREST, 0), (2.3, cv2.INTER_LINEAR, 0), (2.6, cv2.INTER_CUBIC, .4)])
def test_a_fax_enlarged_for_the_screen_keeps_its_steps(opened, scale, how, blur):
    ideal = faxed("fjord", scale, how, blur).image
    _, before, after = edited(opened, faxed("market", scale, how, blur), new="fjord")
    changed = np.argwhere((before != after).any(2))
    (y0, x0), (y1, x1) = changed.min(0), changed.max(0) + 1
    x1 = x0 + int((x1 - x0) * .55)             # The new word; the next one is print that moved
    ink = lambda m: (236 - m[y0:y1, x0:x1, 0].astype(np.float32)) / 216
    new, real = ink(after), ink(ideal)
    # Black and white points `scale` pixels apart: what is between two equal ones is as black or white.
    greys = lambda m: ((m > .15) & (m < .85)).sum() / (m > .15).sum()
    assert abs(greys(new) - greys(real)) < .1
    assert .8 < new.sum() / real.sum() < 1.2
    if how == cv2.INTER_NEAREST:
        whole = after[:after.shape[0] // 3 * 3, :after.shape[1] // 3 * 3, 0]
        assert (whole == whole[1::3, 1::3].repeat(3, 0).repeat(3, 1)).mean() > .999


@pytest.mark.parametrize("colour,quality", [((40, 70, 170), None), ((200, 40, 50), None), ((40, 70, 170), 85)])
def test_a_stamp_runs_on_where_letters_were_removed(opened, colour, quality):
    def rings(word):
        sheet = page(36, lines=lines_with(word))
        y, x = np.mgrid[0:sheet.base.shape[0], 0:sheet.base.shape[1]].astype(np.float32)
        for size in (1, .72):
            ring = np.abs(np.hypot((x - 300) / 130, (y - 140) / 64) - size) * 64
            ink = np.clip(3 - ring, 0, 1)[..., None] * .85
            sheet.base *= 1 - ink + ink * np.float32(colour) / 255
        made = sheet.finish(.6, 1.5)
        return Sample(compressed(made.image, quality), made.truth) if quality else made
    ideal = rings("tavern").image
    _, before, after = edited(opened, rings("market"), new="tavern")
    tint = lambda m: cv2.blur(m[..., 0].astype(np.float32) - m[..., 2], (3, 3))
    real, plain = tint(ideal), np.median(tint(ideal))
    near = cv2.dilate((np.abs(real - plain) > 12).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    near &= (before != after).any(2)
    assert np.abs(tint(after) - real)[near].sum() / np.abs(real - plain)[near].sum() < .225


def test_a_new_word_on_a_photographed_notice_is_not_darker_than_its_neighbours(open_sample):
    doc = open_sample("notice")
    line = line_of(doc, "Village")
    old, new = line["text"].split()[1], "Autumn"
    doc.edit(0, line["id"], line["text"].replace(old, new))
    (x0, y0), (x1, y1) = np.int32(np.min(line["quad"], 0)), np.int32(np.max(line["quad"], 0)) + 1
    luma = doc.current(0)[y0:y1, x0:x1].astype(np.float32) @ np.float32([.299, .587, .114])
    third = luma.shape[1] // 3
    first, middle, last = (np.percentile(luma[:, i * third:(i + 1) * third], 5) for i in range(3))
    assert abs(middle - (first + last) / 2) < 6


def on_ground(kind, old="", new=None):
    """A line of text over a large solid stamp, the corner of a stamp's frame, a map or a photo."""
    wide, high = 760, 330
    ink, paper, font, noise, quality = (36, 34, 36), (240, 237, 228), SERIF, 3, None
    rows = LINES[:4]
    if kind == "stamp":
        rows, noise, quality = ("Order of the north depot", "Total due 4,816.50 pounds", "Please pay within a week",
                                "Thank you for your order"), 5, 80
    if kind == "photo":
        ink, font, quality = (246, 244, 238), "opensans/OpenSans[wdth,wght].ttf", 85
    if kind == "map":
        font, noise, quality = "opensans/OpenSans[wdth,wght].ttf", 2, 85
    sheet = Sheet(wide, high, paper)
    rng = np.random.default_rng(5 if kind == "photo" else 3)
    cloud = lambda k: cv2.resize(rng.normal(size=(high // k + 3, wide // k + 3)).astype(np.float32), (wide, high),
                                 interpolation=cv2.INTER_CUBIC)
    if kind == "map":
        coast = sum(cloud(k) * k for k in (12, 40, 110))
        coast = coast / coast.std() * 22
        land, edge = np.clip(coast + .5, 0, 1)[..., None], .55 * np.exp(-coast ** 2 / 2)[..., None]
        base = np.float32([150, 190, 214]) * (1 - land) + np.float32([222, 212, 180]) * land
        sheet.base = (base * (1 - edge) + np.float32([70, 90, 110]) * edge).astype(sheet.base.dtype)
    if kind == "photo":
        base = np.zeros((high, wide, 3), np.float32) + np.float32([70, 96, 72])
        for k in range(60):
            at, size = (int(rng.integers(0, wide)), int(rng.integers(0, high))), int(rng.integers(12, 40))
            tone = np.float32([[196, 90, 120], [90, 140, 80], [50, 80, 50], [220, 160, 90], [120, 60, 90]][k % 5])
            leaf = np.zeros((high, wide), np.uint8)
            cv2.ellipse(leaf, at, (size, int(size * .45)), int(rng.integers(0, 180)), 0, 360, 255, -1, cv2.LINE_AA)
            leaf = cv2.GaussianBlur(leaf / np.float32(255), (0, 0), 1 + .8 * (k % 3))[..., None]
            base = base * (1 - leaf) + tone * (.7 + .5 * rng.random()) * leaf
        sheet.base = base.astype(sheet.base.dtype)
    if new is not None:
        for i, row in enumerate(rows):
            sheet.text(50, 70 + i * 61, row.replace(old, new) if old else row, font, 34, ink)
    level, colour = np.zeros((high, wide), np.uint8), (190, 50, 60)
    if kind == "stamp":
        cv2.ellipse(level, (410, 150), (210, 110), -8, 0, 360, 235, -1, cv2.LINE_AA)
        colour = (226, 120, 120)
    if kind == "frame":
        for size, thick in (((220, 110), 3), ((204, 94), 1)):
            box = cv2.boxPoints(((550, 65), size, -6))
            cv2.polylines(level, [np.int32(box * 16)], True, 230, thick, cv2.LINE_AA, 4)
        colour = (40, 70, 170)
    sheet.base *= 1 - level[..., None] / np.float32(255) * (1 - np.float32(colour) / 255)
    made = sheet.finish(.6, noise)
    return Sample(compressed(made.image, quality), made.truth) if quality else made


@pytest.mark.parametrize("kind,old,new,mean,most", [
    ("stamp", "4,816.50", "2,975.30", 5, 13), ("frame", "market", "tavern", 2.4, 9),
    ("map", "market", "tavern", 7, 25), ("photo", "market", "tavern", 5, 16)])
def test_what_lies_behind_words_stays_when_they_change(opened, kind, old, new, mean, most):
    ideal, clean = on_ground(kind, old, new).image, on_ground(kind).image
    sample = on_ground(kind, old, old)
    _, before, after = edited(opened, sample, old, new)
    soft = lambda m: cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.2)
    letters = lambda m, wide: cv2.dilate((np.abs(m.astype(np.float32) - clean).max(2) > 40).astype(np.uint8),
                                         np.ones((wide, wide), np.uint8)) > 0
    x, y = np.argwhere((np.abs(ideal.astype(np.float32) - before).max(2) > 60).any(0)).min() - 4, 131
    near = np.zeros(clean.shape[:2], bool)
    near[y-34:y+14, x:] = True
    near &= (letters(before, 9) | letters(ideal, 9)) & ~letters(ideal, 5)
    off = np.abs(soft(after) - soft(clean)).max(2)[near]
    assert off.mean() < mean and np.percentile(off, 95) < most, (off.mean(), np.percentile(off, 95))
    if kind == "frame":
        return
    # Nothing that could be seen between the old letters is lost
    seen = near & ~letters(before, 3)
    lost = np.abs(soft(after) - soft(before)).max(2)[seen] > 20
    assert lost.mean() < .08, lost.mean()


@pytest.mark.parametrize("dot", [True, False])
def test_words_on_flat_colours_of_a_screenshot_can_be_read(opened, dot):
    """The ground has one exact colour there, so no part of it is darker than the rest."""
    sheet = Sheet(560, 90, (235, 235, 235) if dot else (255, 244, 214))
    if dot:
        spot = cv2.circle(np.zeros((90, 560), np.uint8), (285, 43), 6, 255, -1)
        sheet.base[spot > 0] = 24, 90, 188
    else:
        sheet.base[34:36] = sheet.base[:, 213:367] = 220, 53, 69
    sheet.text(40, 55, "Delivery to the market today", "opensans/OpenSans[wdth,wght].ttf",
               27 if dot else 22, (60, 64, 72) if dot else (26, 115, 232))
    _, before, after = edited(opened, sheet.finish(0, 0))
    assert not np.array_equal(before, after)
