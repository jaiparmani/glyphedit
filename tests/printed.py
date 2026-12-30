"""Scanned and photographed pages with a picture in them, for picture editing.

Every page can be made again with another picture printed in the same place and taken by the same
camera. That is what a perfect replacement would look like. People and places are invented.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "tests"), str(ROOT / "showcase")) if p not in sys.path]

import photos                                                                   # noqa: E402
import scenes                                                                   # noqa: E402
from ocr.interfaces import OcrLine                                              # noqa: E402
from ocr.samples import Sheet                                                   # noqa: E402

SERIF, SANS = "ptserif/PT_Serif-Web-Regular.ttf", "opensans/OpenSans[wdth,wght].ttf"
WORDS = ["The path begins behind the church and", "drops through gorse to the harbour,",
         "where boats still leave before dawn.", "In spring the cliffs are white with birds",
         "and the wind carries their noise inland", "as far as the first farms.",
         "Nobody spoke for the first mile, and", "the gulls had the morning to themselves."]


class Truth:
    """Stands in for OCR with the known lines of the page that was drawn last."""
    name = "truth"

    def __init__(self, lines=()):
        self.lines = list(lines)

    def read(self, image):
        return [OcrLine(t.text, .97, np.asarray(t.quad, float)) for t in self.lines]


def portrait(w, h, seed=1, hair=(60, 40, 30), shirt=(60, 90, 140), back=(190, 205, 215)):
    """A drawn person who does not exist."""
    k = 4
    image = Image.new("RGB", (w * k, h * k), back)
    d, u = ImageDraw.Draw(image), w * k / 100
    skin = [(224, 180, 150), (150, 105, 80), (240, 205, 180)][seed % 3]
    d.ellipse((8 * u, 98 * u, 92 * u, 200 * u), fill=shirt)
    d.rectangle((41 * u, 78 * u, 59 * u, 104 * u), fill=tuple(int(v * .86) for v in skin))
    d.ellipse((24 * u, 14 * u, 76 * u, 74 * u), fill=hair)
    d.ellipse((29 * u, 24 * u, 71 * u, 90 * u), fill=skin)
    for x in (40, 60):
        d.ellipse(((x - 4) * u, 50 * u, (x + 4) * u, 55 * u), fill=(250, 250, 250))
        d.ellipse(((x - 2) * u, 50 * u, (x + 2) * u, 55 * u), fill=(40, 30, 30))
        d.line(((x - 6) * u, 45 * u, (x + 6) * u, 44 * u), fill=hair, width=int(1.6 * u))
    d.arc((41 * u, 62 * u, 59 * u, 76 * u), 20, 160, fill=(150, 70, 70), width=int(1.8 * u))
    out = np.asarray(image.resize((w, h), Image.BOX), np.float32)
    shade = np.linspace(1.08, .84, w, dtype=np.float32)[None, :, None]
    return np.clip(out * shade, 0, 255).astype(np.uint8)


def fit(picture, w, h):
    """Cut and scale a picture like the editor's "fill frame"."""
    ph, pw = picture.shape[:2]
    k = max(w / pw, h / ph)
    cw, ch = w / k, h / k
    x, y = (pw - cw) / 2, (ph - ch) / 2
    return np.asarray(Image.fromarray(picture).resize((w, h), Image.LANCZOS, box=(x, y, x + cw, y + ch)))


def ink(picture, paper, black, flat=False):
    """Print: white is the paper, black is the ink. Printers scale light itself; `flat` scales the
    stored values instead, as a faded copy does."""
    g = 1 if flat else 2.2
    x, white, black = ((np.asarray(v, np.float32) / 255) ** g for v in (picture, paper, black))
    return 255 * (black + (white - black) * x) ** (1 / g)


def screen(grey, period, angle):
    """Newspaper dots of one ink. Values are 0 to 1."""
    h, w = grey.shape
    y, x = np.mgrid[0:h * 3, 0:w * 3].astype(np.float32) / 3
    c, s = np.cos(np.radians(angle)) / period, np.sin(np.radians(angle)) / period
    wave = .5 + .25 * (np.cos(2 * np.pi * (c * x + s * y)) + np.cos(2 * np.pi * (c * y - s * x)))
    rank = np.argsort(np.argsort(wave[:180, :180].ravel())) / 180 ** 2          # Same area as the tone
    level = np.interp(wave, np.sort(wave[:180, :180].ravel()), np.sort(rank))
    dots = (cv2.resize(grey, (w * 3, h * 3), interpolation=cv2.INTER_LINEAR) > level).astype(np.float32)
    return cv2.resize(dots, (w, h), interpolation=cv2.INTER_AREA)


def text(sheet, x, y, count=6, size=28, gap=44, colour=(32, 30, 28), start=0):
    for i in range(count):
        sheet.text(x, y + i * gap, WORDS[(start + i) % len(WORDS)], SERIF, size, colour)


def jpeg(image, quality):
    data = cv2.imencode(".jpg", image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return np.ascontiguousarray(cv2.imdecode(data, cv2.IMREAD_COLOR)[..., ::-1])


def crooked(shot, angle):
    h, w = shot.image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    shot.image = cv2.warpAffine(shot.image, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    for item in shot.truth:
        item.quad = item.quad @ m[:, :2].T + m[:, 2]
    shot.where = np.float32(shot.where) @ m[:, :2].T + m[:, 2]
    return shot


def box(x, y, w, h):
    return np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])


def newspaper(picture, period=5.2, angle=45, soft=.9, press=(0, 1)):
    """Greyscale, dots, grain, strong compression."""
    sheet = Sheet(1100, 1000, (206, 206, 206))
    sheet.text(70, 120, "Harbour Reopens", "playfairdisplay/PlayfairDisplay[wght].ttf", 84, (44,) * 3, 700)
    text(sheet, 70, 780, 5, 27, 40, (46,) * 3)
    grey = fit(picture, 760, 520) @ np.float32([.299, .587, .114]) / 255
    grey = press[0] + (press[1] - press[0]) * grey   # Small dots never close or vanish entirely
    sheet.base[190:710, 70:830] = (48 + (206 - 48) * screen(grey, period, angle))[..., None]
    shot = sheet.finish(soft, 5, 5)
    shot.where = box(70, 190, 760, 520)
    shot = crooked(shot, -.7)
    shot.image = jpeg(cv2.cvtColor(cv2.cvtColor(shot.image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB), 72)
    return shot


def gazette(picture):
    """A small tilted cutting on a desk: a sky hardly darker than its paper, and a rule under the headline."""
    sheet = Sheet(740, 700, (226, 219, 200))
    sheet.base[88:91, 70:670] = 60
    text(sheet, 150, 470, 4, 20, 34, (62, 58, 54))
    grey = fit(picture, 440, 294) @ np.float32([.299, .587, .114]) / 255
    sheet.base[118:412, 150:590] = 62 + ((226, 219, 200) - np.float32(62)) * \
        screen(.06 + .9 * grey, 3.4, 45)[..., None]
    for desk in (np.s_[:36], np.s_[-36:], np.s_[:, :36], np.s_[:, -36:]):
        sheet.base[desk] = (58, 48, 42)
    shot = sheet.finish(.5, 7, 6)
    shot.where = box(150, 118, 440, 294)
    shot = crooked(shot, 1.4)
    shot.image = jpeg(shot.image, 88)
    return shot


def lighthouse():
    """What `gazette` had before: a pale sky, brightest above the horizon, over a dark sea."""
    y, x = np.mgrid[:588, :880].astype(np.float32)
    out = np.where(y < 350, 236 + 18 * np.exp(-((x - 640) / 160) ** 2 - ((y - 90) / 40) ** 2) - y / 30 +
                   40 * np.clip((y - 220) / 30, 0, 1), 70 + x / 40)
    out[(np.abs(x - 520) < 30) & (y > 80) & (y < 350) & (y % 60 < 25)] = 60
    return np.repeat(np.clip(out, 0, 255).astype(np.uint8)[..., None], 3, 2)


def neutral(picture):
    """A colour print on cream paper whose greys stay grey: only bare paper is cream."""
    paper = np.float32([236, 226, 200])
    sheet = Sheet(1000, 1100, tuple(int(v) for v in paper))
    text(sheet, 90, 860, 5, 27, 42, (46, 40, 38))
    x = fit(picture, 796, 576).astype(np.float32) / 255
    light = np.clip((x.min(2, keepdims=True) - .94) / .06, 0, 1)
    top = 226 + (paper - 226) * light
    sheet.base[202:778, 92:888] = 38 + (top - 38) * x
    shot = sheet.finish(.8, 3, 8)
    shot.where = box(92, 202, 796, 576)
    shot.image = jpeg(shot.image, 85)
    return shot


def magazine(picture):
    """The showcase's crooked scan, where the photo is brighter than the paper."""
    old = scenes.dusk
    scenes.dusk = lambda *_: fit(picture, 1020, 560)
    try:
        shot = scenes.magazine()
    finally:
        scenes.dusk = old
    m = cv2.getRotationMatrix2D((620, 620), 1.6, .97)
    shot.where = box(110, 570, 1020, 560) @ m[:, :2].T + m[:, 2]
    return shot


def matte(picture):
    """A colour print on cream paper: no pure white or black, a keyline and a caption inside."""
    paper, black = (232, 224, 204), (46, 40, 38)
    sheet = Sheet(1000, 1100, paper)
    text(sheet, 90, 860, 5, 27, 42, black)
    sheet.text(90, 120, "Notes from the shore", "playfairdisplay/PlayfairDisplay[wght].ttf", 70, black, 700)
    sheet.rule(88, 198, 892, 782, black)
    sheet.base[202:778, 92:888] = ink(fit(picture, 796, 576), paper, black)
    shot = sheet.finish(.8, 3.2, 8)
    shot.where = box(88, 198, 804, 584)
    shot.image = jpeg(shot.image, 82)
    return shot


def poster(picture):
    """A phone photo: perspective, a soft shadow and uneven light."""
    paper, black = (236, 232, 222), (30, 28, 34)
    sheet = Sheet(1200, 1500, paper)
    sheet.text(600, 190, "Summer by the Sea", "playfairdisplay/PlayfairDisplay[wght].ttf", 112, (34, 60, 84), 700, anchor="m")
    sheet.base[260:1120, 120:1080] = ink(fit(picture, 960, 860), paper, black)
    text(sheet, 130, 1200, 5, 40, 58, black)
    to, back = photos.flatly([[150, 90], [1010, 150], [1060, 1330], [70, 1250]], 1200, 1500)
    shot = photos.shoot(sheet.base, sheet.truth, (1140, 1420), to, back,
                        lambda x, y: (1.0 - .22 * y) * (1 - .34 / (1 + np.exp(-(x + .45 * y - .82) * 26))),
                        .9, 0, 4, 80, (88, 92, 90), 13)
    shot.where = to(box(120, 260, 960, 860).astype(float))
    return shot


def blocky(picture):
    """A page saved as a very small JPEG."""
    paper = (240, 238, 232)
    sheet = Sheet(900, 900, paper)
    text(sheet, 60, 90, 4, 28, 44)
    sheet.base[260:680, 60:660] = ink(fit(picture, 600, 420), paper, (24, 24, 26), True)
    text(sheet, 60, 750, 3, 28, 44, start=4)
    shot = sheet.finish(.6, 2, 21)
    shot.where = box(60, 260, 600, 420)
    shot.image = jpeg(shot.image, 32)
    return shot


def dark(picture):
    """White print on a dark page."""
    paper = (30, 34, 44)
    sheet = Sheet(1000, 1000, paper)
    sheet.text(80, 120, "Night Ferries", "playfairdisplay/PlayfairDisplay[wght].ttf", 90, (226, 222, 210), 700)
    sheet.base[180:680, 80:880] = ink(fit(picture, 800, 500), (228, 224, 212), (20, 22, 28))
    text(sheet, 80, 760, 5, 27, 42, (214, 210, 200))
    shot = sheet.finish(.7, 3.5, 23)
    shot.where = box(80, 180, 800, 500)
    shot.image = jpeg(shot.image, 85)
    return shot


def screenshot(picture):
    """Exact pixels: nothing may be added."""
    sheet = Sheet(1000, 800, (250, 250, 252))
    sheet.rule(0, 0, 1000, 56, (36, 70, 120))
    text(sheet, 60, 130, 3, 24, 38)
    sheet.base[240:640, 60:700] = fit(picture, 640, 400)
    text(sheet, 60, 700, 2, 24, 38, start=3)
    shot = sheet.finish(0, 0, 1)
    shot.where = box(60, 240, 640, 400)
    return shot


def darkshot(picture):
    """A dark web page, drawn exactly. Its photo has grain of its own and a yellow highlight."""
    sheet = Sheet(520, 900, (22, 24, 30))
    text(sheet, 30, 40, 3, 22, 34, (236, 238, 242))
    shown = fit(picture, 460, 340).astype(np.float32)
    cv2.circle(shown, (330, 90), 34, (255, 226, 150), -1, cv2.LINE_AA)
    shown += cv2.GaussianBlur(np.random.default_rng(3).normal(0, 6, shown.shape), (0, 0), .8)
    sheet.base[190:530, 30:490] = np.clip(shown, 0, 255)
    text(sheet, 30, 580, 4, 22, 34, (200, 204, 212), start=2)
    shot = sheet.finish(0, 0, 1)
    shot.where = box(30, 190, 460, 340)
    return shot


def savedshot(picture):
    """A dark web page with a grainy photo, saved as a JPEG: the page itself is perfectly flat."""
    shot = darkshot(picture)
    shot.image = jpeg(shot.image, 88)
    return shot


def phone(picture):
    """A light phone screen saved as JPEG: a rounded photo, with strong lines near its edge, on a white card."""
    sheet = Sheet(560, 900, (240, 241, 245))
    text(sheet, 36, 70, 2, 24, 38, (40, 42, 48))
    photo = fit(picture, 476, 340).astype(np.float32)
    photo[-12:] = photo[-12:] * .35 + (24, 34, 30)  # A dark bank along the water
    photo[:, 9:13] *= .5                       # A mast near the side
    masks = []
    for x, y, w, h, r in ((26, 170, 508, 480, 40), (42, 186, 476, 340, 28)):
        layer = Image.new("L", (560 * 4, 900 * 4))
        ImageDraw.Draw(layer).rounded_rectangle((x * 4, y * 4, (x + w) * 4 - 1, (y + h) * 4 - 1), r * 4, 255)
        masks.append(np.asarray(layer.resize((560, 900), Image.BOX), np.float32)[..., None] / 255)
    sheet.base += (255 - sheet.base) * masks[0]
    full = sheet.base.copy()
    full[186:526, 42:518] = np.clip(photo, 0, 255)
    sheet.base += (full - sheet.base) * masks[1]
    text(sheet, 50, 570, 2, 22, 36, (40, 42, 48), start=3)
    shot = sheet.finish(0, 0, 1)
    shot.where, shot.radius = box(42, 186, 476, 340), 28
    shot.image = jpeg(shot.image, 95)
    return shot


def darkpage(picture):
    """A dark web page saved as JPEG; the photo starts with a darker strip."""
    sheet = Sheet(760, 760, (18, 20, 26))
    text(sheet, 50, 60, 3, 24, 38, (226, 228, 234))
    photo = fit(picture, 660, 400).astype(np.float32)
    photo[:4] = photo[:4] * .55 + 10
    sheet.base[190:590, 50:710] = np.clip(photo, 0, 255)
    text(sheet, 50, 640, 3, 24, 38, (180, 184, 194), start=2)
    shot = sheet.finish(0, 0, 1)
    shot.where = box(50, 190, 660, 400)
    shot.image = jpeg(shot.image, 86)
    return shot


def orchard(picture, blur=.6, bend=3.5):
    """A pale picture whose only strong colours are dark trees cut by its left and lower edge."""
    paper = (244, 240, 230)
    sheet = Sheet(900, 800, paper)
    sheet.base[120:540, 90:730] = np.clip(fit(picture, 640, 420), 0, 250)
    text(sheet, 90, 620, 3, 24, 38)
    shot = sheet.finish(blur, 2, 33)
    shot.where = box(90, 120, 640, 420)
    y, x = np.mgrid[:800, :900].astype(np.float32)   # The paper bends, so no edge is quite straight
    shot.image = cv2.remap(shot.image, x + bend * np.sin(np.pi * (y - 120) / 420), y - bend * np.sin(np.pi * (x - 90) / 640),
                           cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    shot = crooked(shot, .5)
    shot.image = jpeg(shot.image, 60)
    return shot


def trees():
    """What `orchard` had before: pale sky and grass, and a dark green tree at two edges."""
    y, x = np.mgrid[:840, :1280].astype(np.float32)
    out = np.stack([186 - y / 60, 196 - y / 90, 190 - y / 40], -1)
    out[(x - 20) ** 2 + (y - 420) ** 2 < 70 ** 2] = (24, 74, 34)
    out[(np.abs(x - 640) < 50) & (y > 420)] = (30, 60, 28)
    out[(x - 640) ** 2 + (y - 420) ** 2 < 150 ** 2] = (24, 74, 34)
    return np.clip(out, 0, 255).astype(np.uint8)


def leaflet(picture):
    """A drawn cream page saved as a middling JPEG: the page has no grain, the old picture is textured."""
    sheet = Sheet(900, 800, (245, 236, 214))
    text(sheet, 60, 70, 3, 26, 40, (50, 44, 40))
    sheet.base[220:660, 60:700] = fit(picture, 640, 440)
    text(sheet, 60, 720, 2, 26, 40, (50, 44, 40), start=3)
    shot = sheet.finish(0, 0, 1)
    shot.where = box(60, 220, 640, 440)
    shot.image = jpeg(shot.image, 62)
    return shot


def textured():
    """Soft coloured texture, like leaves or cloth out of focus."""
    rng = np.random.default_rng(9)
    soft = sum(cv2.GaussianBlur(rng.normal(size=(880, 1280, 3)), (0, 0), s) * s * k for s, k in ((2.5, 26), (9, 30)))
    return np.clip(np.float32([120, 128, 104]) + soft, 0, 255).astype(np.uint8)


def recopied(picture):
    """A photocopy of a photocopy: small dots are lost, dirt and swollen dots stay as random specks."""
    sheet = Sheet(1000, 1000, (246, 246, 246))
    text(sheet, 80, 110, 4, 30, 46, (20,) * 3)
    grey = fit(picture, 760, 500) @ np.float32([.299, .587, .114]) / 255
    sheet.base[290:790, 80:840] = (24 + 222 * screen(grey, 5.8, 30))[..., None]
    shot = sheet.finish(1.3, 0, 5)
    rng = np.random.default_rng(8)
    x = cv2.cvtColor(shot.image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    dirt = cv2.GaussianBlur(rng.normal(size=x.shape).astype(np.float32), (0, 0), 1.6)
    x = 1 / (1 + np.exp(-(x + dirt / dirt.std() * .1 - .5) * 16)) * 226 + 18
    x = cv2.GaussianBlur(x, (0, 0), .5) + rng.normal(0, 3, x.shape)
    shot.image = np.repeat(np.clip(x, 0, 255).astype(np.uint8)[..., None], 3, 2)
    shot.where = box(80, 290, 760, 500)
    return shot


def terrace(picture):
    """A picture with evenly repeated fine windows, printed without dots and scanned a little crooked."""
    sheet = Sheet(1000, 800, (250, 248, 244))
    shown = fit(picture, 640, 420).astype(np.float32)
    y, x = np.mgrid[:420, :640]
    shown *= (1 - .02 * (np.cos(2 * np.pi * x / 4.6) + np.cos(2 * np.pi * y / 4.6)))[..., None]
    sheet.base[120:540, 90:730] = np.clip(shown, 0, 250)
    text(sheet, 90, 620, 3, 24, 38)
    shot = sheet.finish(.6, 2, 29)
    shot.where = box(90, 120, 640, 420)
    shot = crooked(shot, 1.7)
    shot.image = jpeg(shot.image, 80)
    return shot


def laid(picture):
    """A photo with whites of its own on a greyish page: lighter than the paper, rougher in the shadows."""
    sheet = Sheet(900, 760, (234, 232, 226))
    text(sheet, 90, 640, 3, 24, 38)
    sheet.base[120:540, 90:730] = 8 + fit(picture, 640, 420) * .96
    shot = sheet.finish(.8, 0, 12)
    shot.where = box(90, 120, 640, 420)
    grain = np.random.default_rng(12).normal(size=shot.image.shape[:2]).astype(np.float32)
    rough = 2.2 * (234 / np.maximum(shot.image @ np.float32([.299, .587, .114]), 20)) ** .6
    shot.image = np.clip(shot.image + (cv2.GaussianBlur(grain, (0, 0), .6) * rough)[..., None], 0, 255)
    shot.image = jpeg(shot.image.round().astype(np.uint8), 88)
    return shot


def blossoms():
    """What `laid` had before: lavender blossoms, bluer than its paper, on a dark ground."""
    out = scenes.dusk(1280, 840) // 3 + 4
    for x, y in ((200, 180), (620, 300), (1000, 200), (420, 620), (900, 640)):
        cv2.circle(out, (x, y), 85, (238, 234, 252), -1, cv2.LINE_AA)
    return out


def card(picture):
    """A club card with a drawn portrait: rounded corners, a white rim and a small format."""
    sheet = Sheet(900, 560, (222, 232, 226))
    sheet.rule(0, 0, 900, 90, (32, 96, 84))
    sheet.text(40, 62, "Seaside Rowing Club", SANS, 40, (240, 244, 238), 700)
    for i, line in enumerate(["Mira Sandvik", "Member since spring", "Boat: Second Wind", "Berth 14"]):
        sheet.text(330, 190 + i * 62, line, SANS, 34, (30, 44, 42), 600)
    layer = Image.new("L", (900 * 4, 560 * 4))
    outer, inner = layer.copy(), layer
    ImageDraw.Draw(outer).rounded_rectangle((44 * 4, 134 * 4, 284 * 4, 434 * 4), 26 * 4, 255)
    ImageDraw.Draw(inner).rounded_rectangle((52 * 4, 142 * 4, 276 * 4, 426 * 4), 18 * 4, 255)
    soft = lambda m: np.asarray(m.resize((900, 560), Image.BOX), np.float32)[..., None] / 255
    sheet.base += (np.float32([250, 250, 248]) - sheet.base) * soft(outer)
    full = sheet.base.copy()
    full[142:426, 52:276] = ink(fit(picture, 224, 284), (244, 244, 240), (28, 30, 32))
    sheet.base += (full - sheet.base) * soft(inner)
    shot = sheet.finish(.7, 3, 31)
    shot.where = box(44, 134, 240, 300)
    shot.image = jpeg(shot.image, 84)
    return shot


def tiny(picture):
    """A small picture beside text."""
    paper = (238, 230, 212)
    sheet = Sheet(700, 420, paper)
    sheet.base[60:126, 50:138] = ink(fit(picture, 88, 66), paper, (40, 36, 34), True)
    text(sheet, 170, 90, 5, 24, 38)
    shot = sheet.finish(.7, 3, 41)
    shot.where = box(50, 60, 88, 66)
    shot.image = jpeg(shot.image, 85)
    return shot


def chart(turn=0):
    """A drawn chart: solid bars, thin regular lines, flat colours."""
    image = Image.new("RGB", (640, 400), (255, 255, 255))
    d = ImageDraw.Draw(image)
    for v in range(8, 640, 8):
        d.line((v, 0, v, 400), fill=(226, 230, 236))
    for v in range(8, 400, 8):
        d.line((0, v, 640, v), fill=(226, 230, 236))
    for i in range(9):
        tall = [90, 160, 240, 200, 310, 280, 130, 350, 220][(i + turn) % 9]
        d.rectangle((30 + i * 66, 390 - tall, 74 + i * 66, 390), fill=[(40, 110, 180), (230, 120, 40)][(i + turn) % 2])
    return np.asarray(image)


def report(picture):
    """A clean digital page saved without loss, with a chart."""
    return screenshot(picture)


def copied(picture):
    """A photocopy of a newspaper: angled dots, then harsh contrast."""
    sheet = Sheet(1000, 1000, (246, 246, 246))
    text(sheet, 80, 110, 4, 30, 46, (20,) * 3)
    grey = fit(picture, 760, 500) @ np.float32([.299, .587, .114]) / 255
    sheet.base[290:790, 80:840] = (24 + 222 * screen(grey, 5.8, 30))[..., None]
    shot = sheet.finish(1.0, 0, 5)
    x = cv2.cvtColor(shot.image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    x = 1 / (1 + np.exp(-(x - .5) * 11)) * 226 + 18
    x = cv2.GaussianBlur(x, (0, 0), .5) + np.random.default_rng(3).normal(0, 3, x.shape)
    shot.image = np.repeat(np.clip(x, 0, 255).astype(np.uint8)[..., None], 3, 2)
    shot.where = box(80, 290, 760, 500)
    return shot


def huge(picture):
    """A finely scanned page with a very large picture."""
    paper = (240, 234, 220)
    sheet = Sheet(3200, 3000, paper)
    text(sheet, 200, 260, 3, 80, 120)
    sheet.base[640:2440, 200:3000] = ink(fit(picture, 2800, 1800), paper, (38, 34, 34))
    text(sheet, 200, 2600, 3, 80, 120, start=3)
    shot = sheet.finish(1.5, 5, 51)
    shot.where = box(200, 640, 2800, 1800)
    return shot


def dimphone(picture):
    """A page photographed by phone in poor light: grey paper, falling light, coarse coloured grain."""
    paper = (236, 230, 218)
    sheet = Sheet(1000, 1000, paper)
    text(sheet, 90, 110, 4, 28, 44)
    sheet.base[300:760, 90:890] = ink(fit(picture, 800, 460), paper, (34, 32, 34))
    text(sheet, 90, 840, 3, 28, 44, start=4)
    y, x = np.mgrid[:1000, :1000].astype(np.float32) / 1000
    light = (.52 - .16 * x - .1 * y)[..., None] * np.float32([1.04, .98, .84])
    shown = cv2.GaussianBlur(sheet.base.astype(np.float32), (0, 0), 1.1) * light
    noise = np.random.default_rng(12).normal(size=(1000, 1000, 3)).astype(np.float32)
    fine = cv2.GaussianBlur(noise, (0, 0), .8)
    noise = np.random.default_rng(13).normal(size=(1000, 1000, 3)).astype(np.float32)
    blots = cv2.GaussianBlur(noise, (0, 0), 2.6)
    shown += fine / fine.std() * 3.2 + blots / blots.std() * 2.4
    shot = sheet.finish(0, 0, 1)
    shot.image = jpeg(np.clip(np.round(shown), 0, 255).astype(np.uint8), 88)
    shot.where = box(90, 300, 800, 460)
    return shot


def slanted(picture):
    """A colour scan that lies crooked: warm paper, rich blacks, the scanner's sharpening."""
    paper = (243, 236, 220)
    sheet = Sheet(1000, 900, paper)
    text(sheet, 100, 110, 3, 26, 40, (28, 26, 28))
    sheet.base[240:680, 100:760] = ink(fit(picture, 660, 440), paper, (22, 20, 24))
    text(sheet, 100, 760, 2, 26, 40, (28, 26, 28), start=3)
    shot = sheet.finish(.8, 2.2, 44)
    shot.where = box(100, 240, 660, 440)
    shot = crooked(shot, 2.3)
    x = shot.image.astype(np.float32)
    x += .7 * (x - cv2.GaussianBlur(x, (0, 0), 1.4))
    shot.image = jpeg(np.clip(np.round(x), 0, 255).astype(np.uint8), 80)
    return shot


def ruled(shot, gap, side="bottom", span=(0, 1), wide=2):
    """The same page with a rule beside the picture, `gap` pixels away: (image, mask of the rule)."""
    q = np.asarray(shot.where, float)
    a, b, inner = dict(bottom=(q[3], q[2], q[0]), left=(q[0], q[3], q[1]))[side]
    out = a - inner
    ends = [a * (1 - t) + b * t + out / np.hypot(*out) * gap for t in span]
    mask = np.zeros(shot.image.shape[:2], np.uint8)
    cv2.line(mask, *(tuple(int(v) for v in np.round(p * 16)) for p in ends), 255, wide, cv2.LINE_AA, 4)
    soft = cv2.GaussianBlur(mask, (0, 0), .6)[..., None] / 255
    ink = np.percentile(shot.image.reshape(-1, 3), 1, axis=0)
    return np.clip(shot.image * (1 - soft) + ink * soft, 0, 255).astype(np.uint8), mask > 0


SCENES = dict(newspaper=newspaper, magazine=magazine, matte=matte, poster=poster, blocky=blocky, dark=dark,
              screenshot=screenshot, card=card, tiny=tiny, huge=huge, report=report, copied=copied,
              coarse=lambda p: newspaper(p, 8.4, 45), fine=lambda p: newspaper(p, 3.4, 45, .6),
              moon=blocky, backdrop=matte, night=copied, nightnews=newspaper, neutral=neutral,
              darkshot=darkshot, savedshot=savedshot, terrace=terrace, phone=phone, darkpage=darkpage,
              orchard=orchard, dimphone=dimphone, slanted=slanted, leaflet=leaflet, recopied=recopied, gazette=gazette, laid=laid,
              paleold=lambda p: newspaper(p, 4, 45, .8, (.03, .95)),
              veryfine=lambda p: newspaper(p, 2.5, 45, .8, (.22, .92)))


def pair(name, old=None, new=None):
    """The page as found, and the page with the new picture printed in it."""
    if name == "card":
        old = portrait(448, 568, 1) if old is None else old
        new = portrait(448, 568, 2, (170, 120, 60), (150, 60, 70), (206, 196, 180)) if new is None else new
    if name == "report":
        old, new = chart() if old is None else old, chart(1) if new is None else new
    if name == "moon":                         # Nothing white in the old picture, much in the new one
        old = scenes.morning(1020, 560) // 2 + 20 if old is None else old
        new = scenes.dusk(1020, 560).astype(np.float32) if new is None else new
        new = np.clip(255 - (255 - new) * .8 * (new.mean(2, keepdims=True) < 170), 0, 255).astype(np.uint8)
        cv2.circle(new, (700, 120), 60, (255, 255, 252), -1, cv2.LINE_AA)
    if name.startswith("night") or name == "slanted":               # A dark new picture shows a bad edge best
        new = scenes.dusk(1020, 560) // 5 if new is None else new
    if name == "neutral":
        old = portrait(1020, 740, 1, back=(212, 213, 215)) if old is None else old
        new = portrait(1020, 740, 2, (170, 120, 60), (150, 60, 70), (200, 202, 205)) if new is None else new
    if name == "orchard":
        old = trees() if old is None else old
    if name == "leaflet":
        old = textured() if old is None else old
    if name == "laid":
        old = blossoms() if old is None else old
    if name == "gazette":
        old = lighthouse() if old is None else old
    if name == "paleold":                      # The old picture was pale; the new one has deep shadows
        old = 150 + scenes.morning(1020, 560) // 3 if old is None else old
    if name == "backdrop":
        old = scenes.dusk(1020, 560) // 2 + 30 if old is None else old
        new = portrait(1020, 560, 2, back=(222, 223, 225)) if new is None else new
    size = (2800, 1800) if name == "huge" else (1020, 560)
    old = scenes.dusk(*size) if old is None else old
    new = scenes.morning(*size) if new is None else new
    return SCENES[name](old), SCENES[name](new), new
