"""Hard pages for the showcase. Every one can be printed again with other wording, which shows
what a perfect edit would look like."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import photos                                                                   # noqa: E402
from ocr.samples import Sheet                                                   # noqa: E402

SANS, SLAB, SERIF = "opensans/OpenSans[wdth,wght].ttf", "zillaslab/ZillaSlab-", "ptserif/PT_Serif-Web-"


def stained(sheet, seed, strength=1.0):
    """Paper with fibres and a coffee ring."""
    h, w = sheet.base.shape[:2]
    rng = np.random.default_rng(seed)
    sheet.base += (photos.grain(rng, h, w, (3, 9, 2.5), (60, 80, 5), (240, 300, 7)) * strength)[..., None]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    ring = np.hypot(x - w * .73, y - h * .3) - h * .23
    mark = np.exp(-(ring / 7) ** 2) * 34 + (ring < 0) * 9
    sheet.base -= mark[..., None] * np.array([.55, .9, 1.35], np.float32) * strength


def runs(sheet, x, y, parts, size, ink):
    """One line in several styles: (file name, text) pairs."""
    for path, text in parts:
        x = sheet.text(x, y, text, path, size, ink) + sheet.font(path, size).getlength(" ") / 4


def guest(hours="7:00 to 10:30", day="every day"):
    """The reported kind of mistake: bold, regular and italic in one line, on a stained card."""
    ink = (44, 38, 40)
    sheet = Sheet(1240, 860, (243, 236, 222))
    stained(sheet, 21)
    b, r, i = SLAB + "Bold.ttf", SLAB + "Regular.ttf", SLAB + "Italic.ttf"
    sheet.text(90, 150, "Harbour Guest House", b, 78, (28, 62, 74))
    rows = [("Breakfast:", f"served {hours},", day), ("Parking:", "free behind the chapel,", "gate closes at dusk"),
            ("Dinner:", "three courses from 19:00,", "book by noon"), ("Boats:", "leave the pier at 9:15 and 14:45,", "calm days only"),
            ("Late arrival:", "ring the brass bell twice,", "then wait")]
    for n, (label, text, note) in enumerate(rows):
        runs(sheet, 90, 290 + n * 112, [(b, label), (r, text), (i, note)], 46, ink)
    to, back = photos.flatly([[96, 110], [1270, 52], [1322, 900], [60, 948]], 1240, 860)
    return photos.shoot(sheet.base, sheet.truth, (1380, 1000), to, back,
                        lambda x, y: 1.04 - .3 / (1 + np.exp(-(x * .7 + y - 1.02) * 16)), .7, 0, 4, 78,
                        (74, 58, 46), 22)


def photocopy(word="lighthouse"):
    """A copy of a copy: skewed, low resolution, broken letters and specks."""
    lines = ["Our second evening on the island ended", f"at the old {word}, where the keeper had",
             "left a lamp burning in the east window.", "Nobody spoke. Far below us the tide was",
             "turning, and the bell began to ring."]
    path = "courierprime/CourierPrime-Regular.ttf"
    sheet = Sheet(1300, 620, (250, 250, 248))
    for i, line in enumerate(lines):
        sheet.text(110, 130 + i * 84, line, path, 46, (20, 20, 22))
    angle = np.deg2rad(-1.7)
    c, s = np.cos(angle), np.sin(angle)
    spin = lambda p, k: (p - (650, 310)) @ np.array([[c, k * s], [-k * s, c]]) * (.62 if k > 0 else 1 / .62)
    to = lambda p: spin(p, 1) + (650 - 230, 310 - 105)

    def back(p):
        q = (p - (420, 205)) / .62
        return q @ np.array([[c, -s], [s, c]]) + (650, 310)
    rng = np.random.default_rng(31)
    shot = photos.shoot(sheet.base, sheet.truth, (840, 410), to, back, lambda x, y: 1 + 0 * x, .55, 0, 7,
                        62, (250, 250, 248), 32)
    image = shot.image.astype(np.float32)
    image = np.clip((image - 128) * 1.25 + 138, 0, 255)                         # Copier contrast
    for _ in range(170):
        cv2.circle(image, (int(rng.integers(840)), int(rng.integers(410))), int(rng.integers(0, 2)),
                   (70, 70, 70), -1, cv2.LINE_AA)
    shot.image = np.ascontiguousarray(image.astype(np.uint8))
    return shot


def timetable(change="14:20"):
    """Small figures in columns, with white print on a dark band and a gradient behind."""
    sheet = Sheet(1300, 800, (0, 0, 0))
    y, x = np.mgrid[0:800, 0:1300].astype(np.float32)
    sheet.base[:] = np.array([214, 230, 228], np.float32) - (x / 1300 * .5 + y / 800)[..., None] * np.array([46, 24, 10])
    sheet.rule(60, 60, 1240, 170, (18, 58, 78))
    f, b = "barlowcondensed/BarlowCondensed-Medium.ttf", "barlowcondensed/BarlowCondensed-Bold.ttf"
    for column, title in zip((90, 560, 780, 1000), ("Island ferry", "Departs", "Arrives", "Pier")):
        sheet.text(column, 134, title, b, 58, (238, 244, 240))
    rows = [("North Harbour", "07:15", "08:05", "2"), ("Seal Bay", "09:40", "10:25", "1"),
            ("Old Lighthouse", "11:05", "12:10", "3"), ("Fern Island", change, "15:35", "2"),
            ("Cable Point", "16:50", "17:30", "1"), ("Harbour Lights", "19:25", "21:00", "4")]
    for n, row in enumerate(rows):
        if n % 2:
            sheet.base[190 + n * 96:286 + n * 96, 60:1240] *= .93
        for column, text in zip((90, 560, 780, 1000), row):
            sheet.text(column, 256 + n * 96, text, f, 50, (24, 40, 52))
    return sheet.finish(.6, 3, 41)


# name: draw, line as printed, new wording, keyword of the new wording, alignment, title, what is hard
TEXT = dict(
    guest=(guest, "Breakfast: served 7:00 to 10:30, every day", "Breakfast: served 6:45 to 11:15, every day",
           ("6:45 to 11:15",), "left"),
    photocopy=(photocopy, "at the old lighthouse, where the keeper had", "at the old boathouse, where the keeper had",
               ("boathouse",), "left"),
    timetable=(timetable, "14:20", "13:55", ("13:55",), "left"),
    **{name: (draw, old, new, (new,), align) for (name, (draw, old, new, _)), align in
       zip(photos.SCENES.items(), ("center", "center", "left", "center", "left"))})


def view(w, h, seed, sky, low, hills, sun=(.68, .36)):
    """An invented landscape: haze, ridges, a low sun and its reflection in water."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = x / w, y / h
    out = np.float32(sky) + (np.float32(low) - np.float32(sky)) * np.clip(y / .62, 0, 1)[..., None] ** 1.4
    away = np.hypot((x - sun[0]) * w / h, y - sun[1])
    out += np.exp(-(away / .22) ** 2)[..., None] * np.float32([70, 48, 18])
    out[away < .055] = (255, 246, 214)
    shore = .70
    for k in range(5):
        far = 1 - k / 4
        ridge = .44 + .05 * k + sum(np.sin(x * f * (1 + k * .3) + rng.uniform(0, 6.3)) * a
                                    for f, a in ((4, .045), (9, .025), (23, .009), (61, .003)))
        colour = np.float32(hills) * (1 - far * .1) + (np.float32(low) - np.float32(hills)) * far * .72
        mask = np.clip((y - ridge) * h, 0, 1)[..., None]
        out = out * (1 - mask) + (colour + (y - ridge)[..., None] * 60 * far) * mask
    line = int(shore * h)
    mirror = out[:line][::-1][:h - line]
    ripple = (np.sin(np.arange(len(mirror)) ** 1.25 * .55) * np.linspace(1, 9, len(mirror))).astype(int)
    for i, shift in enumerate(ripple):
        out[line + i] = np.roll(mirror[i], shift, 0) * (.86 - .25 * i / len(mirror)) + np.float32([4, 10, 14])
    out = cv2.GaussianBlur(out, (0, 0), .8) + rng.normal(size=(h, w, 1)) * 4
    return np.clip(out, 0, 255).astype(np.uint8)


def dusk(w=1020, h=560):
    return view(w, h, 5, (52, 70, 122), (250, 170, 120), (38, 34, 62))


def morning(w=1020, h=560):
    return view(w, h, 9, (112, 170, 206), (246, 232, 204), (24, 74, 70), (.3, .3))


def magazine(drawing=(760, 300)):
    """A crooked, slightly yellow scan. The drawing can be printed elsewhere for comparison."""
    sheet = Sheet(1240, 1240, (244, 237, 220))
    stained(sheet, 51, .45)
    ink = (34, 30, 30)
    sheet.text(110, 170, "Walking the Old Coast", "playfairdisplay/PlayfairDisplay[wght].ttf", 92, ink, 700)
    copy = ["The path begins behind the church and", "drops through gorse to the harbour,",
            "where boats still leave before dawn.", "In spring the cliffs are white with birds",
            "and the wind carries their noise inland."]
    for i, line in enumerate(copy):
        sheet.text(110, 290 + i * 46, line, SERIF + "Regular.ttf", 30, ink)
    sheet.base[570:1130, 110:1130] = dusk()
    x, y = drawing
    y0, x0 = np.mgrid[0:240, 0:340].astype(np.float32)
    away = np.hypot(np.abs(x0 - 170) - 140, np.abs(y0 - 120) - 90)
    inside = (np.abs(x0 - 170) < 140) | (np.abs(y0 - 120) < 90) | (away < 30)
    art = np.float32([26, 88, 104]) - (y0 / 240)[..., None] * 14
    art[np.hypot(x0 - 250, y0 - 70) < 30] = (246, 196, 84)
    for k, colour in enumerate([(70, 140, 140), (120, 178, 160), (222, 226, 196)]):
        art[y0 > 130 + k * 32 + 12 * np.sin(x0 / 26 + k * 2)] = colour
    sheet.base[y:y + 240, x:x + 340][inside] = art[inside]
    flat = sheet.finish(.55, 2.6, 52)
    m = cv2.getRotationMatrix2D((620, 620), 1.6, .97)
    turned = cv2.warpAffine(flat.image, m, (1240, 1240), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    for item in flat.truth:
        item.quad = item.quad @ m[:, :2].T + m[:, 2]
    flat.image = np.ascontiguousarray(turned)
    return flat


def brochure(heading="Eleven quiet coves", stay="Open from May until October", left=None):
    """A real PDF with its own fonts, a turned photo and vector shapes."""
    import io
    import fitz
    from PIL import Image
    fonts = ROOT / "fonts"
    doc = fitz.open()
    page = doc.new_page(width=560, height=440)
    page.draw_rect(page.rect, fill=(.96, .945, .91), color=None)
    page.draw_circle((560, 0), 210, fill=(.86, .91, .89), color=None)
    page.draw_rect((36, 40, 40, 128), fill=(.80, .36, .22), color=None)
    page.insert_font("head", str(fonts / "crimsontext/CrimsonText-Bold.ttf"))
    page.insert_font("body", str(fonts / "crimsontext/CrimsonText-Regular.ttf"))
    page.insert_font("tilt", str(fonts / "crimsontext/CrimsonText-Italic.ttf"))
    page.insert_text((52, 80), heading, fontsize=40, fontname="head", color=(.08, .2, .24))
    page.insert_text((52, 114), stay, fontsize=18, fontname="tilt", color=(.55, .24, .14))
    for i, line in enumerate(["Each one has clear water, a", "bench and nobody selling ice", "cream. The path is steep, so",
                              "wear proper shoes and carry", "more water than you think."]):
        page.insert_text((52, 176 + i * 25), line, fontsize=16, fontname="body", color=(.15, .15, .17))
    stream = io.BytesIO()
    Image.fromarray(dusk(840, 560) if left is None else left).save(stream, "JPEG", quality=93)
    page.draw_rect((290, 150, 530, 326), fill=(1, 1, 1), color=(.85, .83, .8), width=.7,
                   morph=(fitz.Point(410, 238), fitz.Matrix(1, 1).prerotate(5)))
    # Placed by its own matrix, turned five degrees like the frame behind it.
    xref = page.insert_image((0, 0, 1, 1), stream=stream.getvalue(), keep_proportion=False)
    page.clean_contents()
    name = next(i[7] for i in page.get_images() if i[0] == xref)
    c, s = np.cos(np.radians(5)), np.sin(np.radians(5))
    w, h, cx, cy = 222, 148, 410, 440 - 236
    body = page.read_contents()
    cut = body.rfind(b"q", 0, body.rfind(b"/" + name.encode()))
    place = np.array([w * c, w * s, -h * s, h * c, cx - (w * c - h * s) / 2, cy - (w * s + h * c) / 2])
    end = body.find(b"Q", cut) + 1
    body = body[:cut] + b"q %s cm /%s Do Q" % (b" ".join(b"%.4f" % v for v in place), name.encode()) + body[end:]
    doc.update_stream(page.get_contents()[0], body)
    doc.subset_fonts()
    return doc.tobytes(garbage=3, deflate=True)
