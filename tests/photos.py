"""Difficult camera pictures of printed text.

Each scene is drawn flat, then photographed by a simulated camera: perspective, curved or
crumpled surfaces, uneven light, blur, sensor noise and JPEG compression. Because the camera is
repeatable, the same picture can be taken with different wording to show the ideal result.
"""
from functools import lru_cache

import cv2
import numpy as np

from ocr import geometry as geo
from ocr.samples import Sample, Sheet

S = {"bodoni": "bodonimoda/BodoniModa[opsz,wght].ttf", "fraktur": "unifrakturcook/UnifrakturCook-Bold.ttf",
     "caps": "playfairdisplaysc/PlayfairDisplaySC-Bold.ttf", "anton": "anton/Anton-Regular.ttf",
     "slab": "zillaslab/ZillaSlab-Bold.ttf", "serif": "ptserif/PT_Serif-Web-Regular.ttf",
     "bebas": "bebasneue/BebasNeue-Regular.ttf", "garamond": "crimsontext/CrimsonText-Regular.ttf"}


def grain(rng, h, w, *scales):
    out = np.zeros((h, w), np.float32)
    for sy, sx, strength in scales:
        coarse = rng.normal(size=(max(2, int(h / sy) + 2), max(2, int(w / sx) + 2))).astype(np.float32)
        out += cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC) * strength
    return out


def shoot(flat, truth, size, forward, inverse, light, blur=.7, motion=0, noise=4, quality=80,
          surround=(60, 58, 55), seed=1):
    """Take the picture. `forward` maps flat points to the photo, `inverse` the reverse."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    points = inverse(np.stack([xx.ravel(), yy.ravel()], 1).astype(np.float64)).astype(np.float32)
    mx, my = points[:, 0].reshape(h, w), points[:, 1].reshape(h, w)
    big = cv2.GaussianBlur(flat, (0, 0), .5)
    out = cv2.remap(big, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=surround).astype(np.float32)
    out *= light(xx / w, yy / h)[..., None]
    if blur:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    if motion:
        kernel = np.zeros((motion, motion), np.float32)
        cv2.line(kernel, (0, motion // 3), (motion - 1, motion - 1 - motion // 3), 1, 1)
        out = cv2.filter2D(out, -1, kernel / kernel.sum())
    rng = np.random.default_rng(seed)
    # Shot noise grows with brightness; colour channels differ, as on a real sensor.
    out += rng.normal(size=out.shape) * noise * np.sqrt(np.clip(out, 8, 255) / 128)
    image = np.clip(np.round(out), 0, 255).astype(np.uint8)
    ok, data = cv2.imencode(".jpg", image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)[..., ::-1]
    for item in truth:
        item.quad = forward(item.quad)
    return Sample(np.ascontiguousarray(image), truth)


def flatly(corners, w, h):
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(corners))
    back = np.linalg.inv(m)
    return (lambda p: geo.project(m, p)), (lambda p: geo.project(back, p))


def sign(line="The Old Bakery", small="FRESH BREAD EVERY MORNING"):
    """Blackletter on rough painted wood, seen from the side in raking light."""
    sheet = Sheet(1500, 700, (0, 0, 0))
    rng = np.random.default_rng(11)
    wood = grain(rng, 700, 1500, (3, 160, 9), (12, 400, 10), (2, 14, 4))
    wood -= 46 * np.exp(-((np.arange(700) % 175 - 3) / 2.5) ** 2)[:, None]   # Gaps between planks
    sheet.base[:] = np.array([64, 88, 78], np.float32) + wood[..., None] * np.array([1, 1.05, .95])
    sheet.text(750, 360, line, S["fraktur"], 210, (236, 214, 150), anchor="m")
    sheet.text(750, 540, small, S["bebas"], 84, (232, 226, 208), None, 6, "m")
    # Paint takes on some of the wood's roughness.
    sheet.base += wood[..., None] * .5
    to, back = flatly([[130, 210], [1420, 90], [1450, 800], [100, 690]], 1500, 700)
    return shoot(sheet.base, sheet.truth, (1560, 920), to, back,
                 lambda x, y: .72 + .5 * x - .15 * y, .8, 0, 5, 82, seed=2)


def jar(line="Golden Honey", small="gathered in the high meadows"):
    """A label wrapped around a jar: letters narrow and curve towards the sides."""
    w, h = 1300, 760
    sheet = Sheet(w, h, (243, 228, 188))
    sheet.rule(30, 40, w - 30, 46, (120, 72, 20))
    sheet.rule(30, h - 46, w - 30, h - 40, (120, 72, 20))
    sheet.text(w / 2, 330, line, S["caps"], 128, (104, 54, 14), anchor="m")
    sheet.text(w / 2, 450, small, S["garamond"], 56, (92, 60, 30), anchor="m")
    radius, cx, top, bend = 620.0, 700.0, 110.0, 46.0

    def forward(p):
        t = (p[:, 0] - w / 2) / radius
        return np.stack([cx + radius * np.sin(t), top + p[:, 1] + bend * np.cos(t)], 1)

    def inverse(p):
        s = np.clip((p[:, 0] - cx) / radius, -.9999, .9999)
        t = np.arcsin(s)
        out = np.stack([w / 2 + radius * t, p[:, 1] - top - bend * np.cos(t)], 1)
        out[np.abs(p[:, 0] - cx) >= radius] = -99
        return out

    def light(x, y):
        s = np.clip((x * 1400 - cx) / radius, -1, 1)
        return .5 + .55 * np.sqrt(1 - s ** 2) + .22 * np.exp(-((x - .33) / .05) ** 2)
    return shoot(sheet.base, sheet.truth, (1400, 980), forward, inverse, light, .8, 0, 4, 80, seed=3)


def shadow(line="Slow Travel", small="Twelve quiet towns worth the detour"):
    """A magazine photographed by hand: hard shadow, slight motion blur, strong compression."""
    sheet = Sheet(1200, 900, (0, 0, 0))
    yy, xx = np.mgrid[0:900, 0:1200].astype(np.float32)
    sheet.base[:] = np.array([226, 196, 178], np.float32) - (yy / 900)[..., None] * np.array([40, 24, 4])
    sheet.text(80, 270, line, S["bodoni"], 190, (34, 30, 46), None)
    sheet.text(86, 380, small, S["serif"], 50, (40, 36, 52))
    to, back = flatly([[90, 120], [1260, 60], [1330, 960], [40, 880]], 1200, 900)

    def light(x, y):
        edge = 1 / (1 + np.exp(-(x - .55 + .35 * (y - .4)) * 70))   # Shadow falls across the text
        return 1.02 - .42 * edge
    return shoot(sheet.base, sheet.truth, (1380, 1020), to, back, light, .8, 4, 4, 58, seed=4)


def night(line="MIDNIGHT MARKET", small="STREET FOOD AND LIVE JAZZ"):
    """A poster pasted on brick, in dim light with heavy sensor noise."""
    sheet = Sheet(1300, 800, (0, 0, 0))
    rng = np.random.default_rng(12)
    y, x = np.mgrid[0:800, 0:1300]
    row = y // 74
    joint = ((y % 74) < 7) | (((x + (row % 2) * 90) % 180) < 7)
    brick = grain(rng, 800, 1300, (4, 5, 5), (40, 60, 7)) - joint * 20
    sheet.base[:] = np.array([112, 52, 44], np.float32) + brick[..., None]
    sheet.text(650, 370, line, S["anton"], 150, (238, 222, 90), anchor="m")
    sheet.text(650, 500, small, S["bebas"], 92, (232, 230, 224), anchor="m")
    sheet.base += brick[..., None] * .45
    to, back = flatly([[60, 60], [1330, 150], [1310, 840], [90, 900]], 1300, 800)
    return shoot(sheet.base, sheet.truth, (1400, 960), to, back,
                 lambda x, y: .34 + .4 * np.exp(-((x - .4) ** 2 + (y - .35) ** 2) * 4), .9, 0, 9, 70, seed=5)


def crumpled(line="Letters from the Coast", small=("The harbour was silent when we came,",
             "and only the gulls seemed to notice", "our small boat drifting to the pier.")):
    """A page that has been folded and creased, so its lines are gently wavy."""
    sheet = Sheet(1200, 800, (236, 230, 216))
    sheet.text(90, 200, line, S["slab"], 96, (42, 38, 40))
    for i, text in enumerate(small):
        sheet.text(90, 330 + i * 78, text, S["serif"], 50, (48, 44, 46))
    rng = np.random.default_rng(13)
    height = grain(rng, 920, 1320, (190, 260, 1.0))
    height = cv2.GaussianBlur(height, (0, 0), 30)
    gx, gy = np.gradient(height, axis=1), np.gradient(height, axis=0)
    dx, dy = gx / np.abs(gx).max() * 5, gy / np.abs(gy).max() * 5

    def look(field, p):
        return field[np.clip(p[:, 1].astype(int), 0, 919), np.clip(p[:, 0].astype(int), 0, 1319)]

    def inverse(p):
        return np.stack([p[:, 0] - 60 + look(dx, p), p[:, 1] - 60 + look(dy, p)], 1)

    def forward(p):
        q = p + 60
        return np.stack([q[:, 0] - look(dx, q), q[:, 1] - look(dy, q)], 1)
    shade = 1 + (gx + gy) / np.abs(gx + gy).max() * .16
    return shoot(sheet.base, sheet.truth, (1320, 920), forward, inverse, lambda x, y: shade, .7, 0,
                 3.5, 80, seed=6)


# scene, line to edit, new wording, true family
SCENES = {
    "sign": (sign, "The Old Bakery", "The Old Library", "UnifrakturCook"),
    "jar": (jar, "Golden Honey", "Golden Syrup", "Playfair Display SC"),
    "shadow": (shadow, "Slow Travel", "Slow Living", "Bodoni Moda"),
    "night": (night, "MIDNIGHT MARKET", "MIDNIGHT PARADE", "Anton"),
    "crumpled": (crumpled, "Letters from the Coast", "Letters from the Forest", "Zilla Slab"),
}


@lru_cache(None)
def make(name):
    return SCENES[name][0]()


@lru_cache(None)
def ideal(name):
    """The same photograph, if the print had carried the new wording."""
    return SCENES[name][0](SCENES[name][2]).image
