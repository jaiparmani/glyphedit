"""Synthetic pages with known text and fonts, for the sample menu and the tests.

All wording is invented. Only bundled fonts are used, so results match on every computer.
"""
from dataclasses import dataclass, field
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import geometry as geo

FONTS = Path(__file__).resolve().parent.parent / "fonts"
S = 4                                          # Drawing is averaged down from this scale


@dataclass
class Truth:
    text: str
    family: str
    size: float
    color: tuple
    quad: np.ndarray


@dataclass
class Sample:
    image: np.ndarray
    truth: list = field(default_factory=list)


class Sheet:
    def __init__(self, width, height, paper):
        self.size = (width, height)
        self.base = np.empty((height, width, 3), np.float32)
        self.base[:] = paper
        self.truth = []

    def font(self, path, size, weight=None):
        face = ImageFont.truetype(str(FONTS / path), size * S,
                                  layout_engine=ImageFont.Layout.BASIC)
        if weight:
            face.set_variation_by_axes([weight])
        return face

    def text(self, x, y, text, path, size, color, weight=None, spacing=0.0, anchor="l"):
        """Draw one line with its baseline at y."""
        face = self.font(path, size, weight)
        width = face.getlength(text) / S + spacing * (len(text) - 1)
        x -= width / 2 if anchor == "m" else width if anchor == "r" else 0
        top, bottom = int(y - size * 1.3), int(y + size * .5)
        left = int(x - size * .3)
        w = int(width + size * .8)
        layer = Image.new("L", (w * S, (bottom - top) * S))
        draw = ImageDraw.Draw(layer)
        pen = (x - left) * S
        if spacing:
            for char in text:
                draw.text((pen, (y - top) * S), char, font=face, fill=255, anchor="ls")
                pen += face.getlength(char) + spacing * S
        else:
            draw.text((pen, (y - top) * S), text, font=face, fill=255, anchor="ls")
        alpha = np.asarray(layer.resize((w, bottom - top), Image.BOX), np.float32)[..., None] / 255
        view = self.base[top:bottom, left:left+w]
        alpha = alpha[:view.shape[0], :view.shape[1]]
        view[:] = view * (1 - alpha) + np.array(color, np.float32) * alpha
        box = layer.resize((w, bottom - top), Image.BOX).point(lambda v: 255 * (v > 90)).getbbox()
        quad = np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]],
                        float) + (left, top)
        self.truth.append(Truth(text, path.split("/")[0], size, color, quad))
        return x + width

    def column(self, x, y, width, lines, path, size, leading, color, weight=None):
        """Justified lines, like a newspaper column."""
        face = self.font(path, size, weight)
        for i, line in enumerate(lines):
            words = line.split()
            total = sum(face.getlength(w) for w in words) / S
            gap = (width - total) / max(1, len(words) - 1)
            if i == len(lines) - 1 or gap > size * .9:
                gap = size * .27
            start, first = x, len(self.truth)
            for word in words:
                start = self.text(start, y, word, path, size, color, weight) + gap
            parts = self.truth[first:]
            del self.truth[first:]
            points = np.concatenate([p.quad for p in parts])
            low, high = points.min(0), points.max(0)
            self.truth.append(Truth(line, path.split("/")[0], size, color, np.array(
                [low, [high[0], low[1]], high, [low[0], high[1]]])))
            y += leading
        return y

    def rule(self, x0, y0, x1, y1, color):
        self.base[int(y0):int(y1), int(x0):int(x1)] = color

    def finish(self, blur=.5, noise=3.0, seed=1):
        rng = np.random.default_rng(seed)
        h, w = self.base.shape[:2]
        image = cv2.GaussianBlur(self.base, (0, 0), blur) if blur else self.base
        fine = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), .7)
        slow = cv2.resize(rng.normal(size=(h // 60 + 2, w // 60 + 2)).astype(np.float32), (w, h),
                          interpolation=cv2.INTER_CUBIC)
        image = image + (fine / fine.std() * noise + slow * noise * .5)[..., None]
        return Sample(np.clip(np.round(image), 0, 255).astype(np.uint8), self.truth)


PLAYFAIR, SERIF = "playfairdisplay/PlayfairDisplay[wght].ttf", "ptserif/PT_Serif-Web-Regular.ttf"
FRANKLIN = "librefranklin/LibreFranklin[wght].ttf"


def clipping():
    ink, grey = (38, 36, 34), (70, 67, 62)
    sheet = Sheet(1500, 1120, (229, 222, 204))
    sheet.rule(70, 60, 1430, 63, ink)
    sheet.text(70, 98, "THE HARBOUR GAZETTE", FRANKLIN, 24, ink, 600, 2.0)
    sheet.text(1430, 98, "Tuesday, 14 March", SERIF, 24, grey, anchor="r")
    sheet.rule(70, 116, 1430, 118, ink)
    sheet.text(70, 226, "Old Lighthouse Opens", PLAYFAIR, 104, ink, 700)
    sheet.text(70, 336, "Its Doors to Visitors", PLAYFAIR, 104, ink, 700)
    sheet.text(70, 402, "Volunteers spent nine years restoring the tower and its lamp",
               FRANKLIN, 34, grey, 400)
    left = """The lighthouse at Marrow Point will
welcome its first visitors on Saturday
after a long repair led by residents of
the nearby village. The stone tower was
closed for more than forty years while
storms wore away its northern wall.
Engineers replaced the iron stairs and
cleaned each pane of the great lamp by
hand. The old keeper's cottage is now a
small museum with maps, letters and a
working model of the original clock.
Entry is free for children.""".split("\n")
    middle = """Local schools helped to collect stories
from families who once lived beside the
water. Many remembered the sound of
the fog bell and the boats that waited
for its signal before turning home.
The council expects about nine hundred
guests in the opening week. A ferry will
leave the main pier every hour, and a
second boat may be added in summer if
the weather stays calm.""".split("\n")
    sheet.column(70, 470, 420, left, SERIF, 24, 32, ink)
    sheet.column(540, 470, 420, middle, SERIF, 24, 32, ink)
    sheet.rule(514, 450, 515, 850, grey)
    # A photograph, to check that pictures are left alone.
    h, w = 330, 420
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    photo = 190 - 70 * yy / h + 14 * np.sin(xx / 23 + yy / 40)
    photo[(np.abs(xx - 210) < 34 - (yy - 60) * -.05) & (yy > 60)] = 70
    photo[yy > 260] = 95 + 12 * np.sin(xx[yy > 260] / 7)
    dots = (np.sin(xx * 1.4) * np.sin(yy * 1.4) + 1) * 20 - 20
    sheet.base[450:450+h, 1010:1010+w] = (photo + dots)[..., None] * np.array([1, .98, .92])
    sheet.text(1010, 812, "The tower seen from the harbour wall", SERIF, 21, grey)
    sheet.text(70, 940, "Ferry Times Change", PLAYFAIR, 58, ink, 700)
    sheet.column(70, 990, 890, """Boats to the island will run later on weekdays from the first of April, the office said.
Passengers should check the notice board at the pier before they travel.""".split("\n"),
                 SERIF, 24, 32, ink)
    return sheet.finish(.55, 3.2)


def poster():
    sheet = Sheet(1200, 1600, (0, 0, 0))
    yy, xx = np.mgrid[0:1600, 0:1200].astype(np.float32)
    top, low = np.array([24, 52, 92], np.float32), np.array([222, 96, 58], np.float32)
    sheet.base[:] = top + (low - top) * (yy / 1600)[..., None] ** 1.3
    sun = np.hypot(xx - 600, yy - 980) < 250
    sheet.base[sun] = (248, 196, 92)
    cream = (252, 240, 214)
    sheet.text(600, 250, "SUMMER NIGHTS", "anton/Anton-Regular.ttf", 170, cream, anchor="m")
    sheet.text(600, 360, "OPEN AIR CINEMA", "oswald/Oswald[wght].ttf", 78, cream, 500, 6, "m")
    sheet.text(600, 1370, "Friday 18 July", "abrilfatface/AbrilFatface-Regular.ttf", 96, cream,
               anchor="m")
    sheet.text(600, 1450, "Riverside Park, gates open at seven", FRANKLIN, 40, cream, 500, anchor="m")
    return sheet.finish(.4, 1.2, 2)


def magazine():
    """Light text over a busy, photo-like background."""
    sheet = Sheet(1400, 1000, (0, 0, 0))
    rng = np.random.default_rng(5)
    field_ = sum(cv2.resize(rng.normal(size=(1000 // k + 2, 1400 // k + 2)).astype(np.float32),
                            (1400, 1000), interpolation=cv2.INTER_CUBIC) * k ** .8
                 for k in (6, 14, 40, 120))
    field_ = field_ / field_.std()
    sheet.base[:] = np.array([52, 84, 70], np.float32) + field_[..., None] * np.array([12, 15, 12])
    white = (246, 244, 236)
    sheet.text(90, 200, "Into the Quiet Forest", "dmserifdisplay/DMSerifDisplay-Regular.ttf", 112, white)
    sheet.text(90, 270, "A three day walk through moss, rain and birdsong",
               "lora/Lora[wght].ttf", 40, white, 400)
    sheet.column(90, 760, 560, """The path begins behind the old
sawmill and climbs for an hour
before the first clearing.""".split("\n"), "lora/Lora[wght].ttf", 34, 48, white, 400)
    return sheet.finish(.5, 1.5, 3)


def notice():
    """A page photographed at an angle."""
    ink = (30, 34, 48)
    sheet = Sheet(1200, 900, (240, 238, 232))
    sheet.text(100, 170, "Village Spring Fair", "zillaslab/ZillaSlab-Bold.ttf", 92, ink)
    for i, line in enumerate(["Saturday 9 May, ten until four", "Fresh bread, music and old books",
                              "Bring a basket and a friend", "Meet beside the mill pond",
                              "Entry two pounds at the gate"]):
        sheet.text(100, 300 + i * 92, line, "zillaslab/ZillaSlab-Regular.ttf", 54, ink)
    flat = sheet.finish(.4, 0, 4)
    quad = np.float32([[150, 130], [1290, 60], [1370, 1010], [90, 900]])
    matrix = cv2.getPerspectiveTransform(np.float32([[0, 0], [1200, 0], [1200, 900], [0, 900]]), quad)
    out = cv2.warpPerspective(flat.image, matrix, (1460, 1080), flags=cv2.INTER_AREA,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(92, 74, 58))
    rng = np.random.default_rng(6)
    yy, xx = np.mgrid[0:1080, 0:1460].astype(np.float32)
    shade = 1 - .16 * (xx / 1460) - .08 * (yy / 1080)
    noise = cv2.GaussianBlur(rng.normal(size=(1080, 1460)).astype(np.float32), (0, 0), .7)
    out = np.clip(out * shade[..., None] + (noise * 3.5)[..., None], 0, 255).astype(np.uint8)
    for item in flat.truth:
        item.quad = geo.project(matrix, item.quad)
    return Sample(out, flat.truth)


def sideways():
    """The clipping scanned on its side, reading upwards."""
    sample = clipping()
    height, width = sample.image.shape[:2]
    for item in sample.truth:
        x, y = item.quad.T
        item.quad = np.stack([y, width - x], 1)
    return Sample(np.ascontiguousarray(np.rot90(sample.image)), sample.truth)


SAMPLES = {"clipping": ("Newspaper clipping", clipping), "poster": ("Event poster", poster),
           "magazine": ("Magazine page", magazine), "notice": ("Photographed notice", notice)}


@lru_cache(0 if os.environ.get("GLYPHEDIT_HOSTED") == "1" else 8)    # Up to 100 MB each
def make(name):
    return (SAMPLES[name][1] if name in SAMPLES else {"sideways": sideways}[name])()
