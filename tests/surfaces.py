"""Printed surfaces that can be drawn with and without their text, to judge what lies under it."""
import cv2
import numpy as np

from ocr.samples import Sheet
from photos import grain

SANS, SERIF = "opensans/OpenSans[wdth,wght].ttf", "ptserif/PT_Serif-Web-Regular.ttf"
SLAB, ANTON = "zillaslab/ZillaSlab-Bold.ttf", "anton/Anton-Regular.ttf"
DARK, LIGHT, BLUE = (34, 32, 36), (240, 238, 230), (30, 60, 160)


def flat(colour, h, w):
    return np.broadcast_to(np.float32(colour), (h, w, 3)).copy()


def grid(h, w):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return y, x


def rise(d):
    return 1 / (1 + np.exp(-np.clip(d, -50, 50)))


def paper(h, w):
    return flat((243, 236, 222), h, w) + grain(np.random.default_rng(2), h, w, (3, 9, 2.5), (60, 80, 5))[..., None]


def ruled(h, w):
    out = flat((248, 246, 238), h, w)
    for y in range(18, h, 40):
        out[y:y+2] = (150, 180, 215)
    out[:, 60:62] = (225, 140, 140)
    return out


def squared(h, w):
    out = flat((250, 250, 247), h, w)
    out[::22] = out[:, ::22] = (170, 205, 220)
    return out


def form(h, w):
    out = flat((252, 252, 250), h, w)
    for x0, x1 in ((30, 520), (540, w - 30)):
        for y0 in (20, 120, 220):
            cv2.rectangle(out, (x0, y0), (x1, y0 + 90), (60, 60, 60), 2)
    return out


def table(h, w):
    out = flat((255, 255, 255), h, w)
    for i, y in enumerate(range(0, h, 76)):
        if i % 2:
            out[y:y+76] = (232, 240, 248)
        out[y:y+1] = (120, 130, 140)
    out[:, 100::210] = (120, 130, 140)
    return out


def underlined(h, w):
    out = flat((255, 255, 255), h, w)
    for y in range(150, h, 110):
        out[y+6:y+9, 40:700] = BLUE
    return out


def security(h, w):
    y, x = grid(h, w)
    out = flat((236, 240, 230), h, w)
    for k, ink in enumerate([(26, 10, 18), (10, 22, 8), (18, 14, 26)]):
        wave = np.sin((y + 14 * np.sin(x / 38 + k * 2.1) + k * 7) / 3.2 + k)
        out -= (np.clip(wave - .55, 0, 1) * 2)[..., None] * np.float32(ink)
    return out


def wood(h, w):
    streaks = grain(np.random.default_rng(11), h, w, (3, 160, 9), (12, 400, 10), (2, 14, 4))
    streaks -= 46 * np.exp(-((np.arange(h) % 175 - 3) / 2.5) ** 2)[:, None]
    return np.float32([64, 88, 78]) + streaks[..., None] * np.float32([1, 1.05, .95])


def oak(h, w):
    rng = np.random.default_rng(4)
    y = grid(h, w)[0] + grain(rng, h, w, (60, 300, 14))
    rings = np.sin(y / 4.5 + np.sin(y / 17) * 2) * 9 + grain(rng, h, w, (1.5, 40, 5))
    return np.float32([196, 150, 104]) + rings[..., None] * np.float32([1, .95, .8])


def fabric(h, w):
    (y, x), k = grid(h, w), 2 * np.pi / 5.3
    weave = np.sin(x * k) * np.sign(np.sin(y * k / 2)) + np.sin(y * k) * np.sign(np.sin(x * k / 2))
    weave = weave * 9 + grain(np.random.default_rng(5), h, w, (3, 60, 5), (60, 3, 5), (30, 30, 3))
    return np.float32([70, 92, 130]) + weave[..., None]


def metal(h, w):
    shine = grain(np.random.default_rng(6), h, w, (1.2, 220, 9), (1, 30, 5)) + 26 * np.sin(grid(h, w)[1] / w * 7 + .4)
    return np.float32([168, 170, 174]) + shine[..., None]


def gradient(h, w):
    y, x = grid(h, w)
    t = ((x * .7 + y) / (w * .7 + h))[..., None]
    return np.float32([30, 60, 140]) * (1 - t) + np.float32([220, 90, 120]) * t


def crumpled(h, w):
    rng = np.random.default_rng(8)
    y, x = grid(h, w)
    shade = grain(rng, h, w, (2, 2, 1.5))
    for _ in range(26):
        a = rng.uniform(0, np.pi)
        d = (x - rng.uniform(0, w)) * np.cos(a) + (y - rng.uniform(0, h)) * np.sin(a)
        shade += np.tanh(d / rng.uniform(2, 5)) * rng.uniform(2, 7) * np.exp(-np.abs(d) / rng.uniform(30, 90))
    return np.float32([233, 226, 212]) + shade[..., None]


def halftone(h, w):
    (y, x), k = grid(h, w), 2 * np.pi / 5.7 / np.sqrt(2)
    screen = (np.cos((x + y) * k) + np.cos((y - x) * k)) / 4 + .5
    dots = rise((screen - .85 + .5 * x / w) * 14)
    return np.float32([240, 232, 214]) - dots[..., None] * np.float32([190, 180, 160])


def newsprint(h, w):
    rng = np.random.default_rng(10)
    specks = cv2.GaussianBlur((rng.random((h, w)) < .0012).astype(np.float32), (0, 0), .9) * 220
    return np.float32([216, 210, 196]) + (grain(rng, h, w, (1.5, 1.5, 5), (2, 7, 3), (50, 70, 4)) - specks)[..., None]


def vignette(h, w):
    y, x = grid(h, w)
    away = np.hypot((x - w / 2) / w, (y - h / 2) / h * .6)
    return np.float32([120, 140, 150]) * (1.25 - 1.9 * away ** 2)[..., None]


def shadow(h, w):
    y, x = grid(h, w)
    dim = 1 - .4 * rise((x - w * .5 + .8 * (y - h / 2)) / 5) - .1 * rise((h * .55 + .05 * x - y) / 2.5)
    return np.float32([232, 222, 204]) * dim[..., None]


def fold(h, w):
    y, x = grid(h, w)
    d, e = y - h * .5 - .03 * (x - w / 2), x - w * .45
    dim = 1 - .10 * np.exp(-(d / 2) ** 2) - .05 * np.tanh(d / 14) * np.exp(-np.abs(d) / 80) \
        - .12 * np.exp(-(e / 1.6) ** 2) + .05 * np.exp(-((e - 4) / 2) ** 2)
    return np.float32([240, 236, 226]) * dim[..., None]


def brick(h, w):
    y, x = np.mgrid[0:h, 0:w]
    joint = ((y % 74) < 7) | (((x + (y // 74 % 2) * 90) % 180) < 7)
    return np.float32([52, 26, 22]) + (grain(np.random.default_rng(12), h, w, (4, 5, 4), (40, 60, 5)) - joint * 11)[..., None]


def screen(h, w):
    out = flat((24, 26, 30), h, w)
    out[h // 2:] = (250, 251, 252)
    return out


def plain(*colour):
    return lambda h, w: flat(colour, h, w)


# name: background, camera or scanner, ink, size, font
SURFACES = dict(
    paper=(paper, dict(quality=78), DARK, 46, SLAB),
    scan=(plain(236, 232, 222), dict(noise=4, soft=.7), DARK, 30, SERIF),
    ruled=(ruled, dict(noise=2.5, quality=80), (30, 40, 110), 44, SANS),
    squared=(squared, dict(noise=2, quality=85), DARK, 40, SANS),
    form=(form, dict(noise=2, quality=70), DARK, 64, SANS),
    table=(table, dict(noise=0, blur=0), DARK, 44, SANS),
    underlined=(underlined, dict(noise=0, blur=0), BLUE, 54, SANS),
    underlined_jpeg=(underlined, dict(noise=2, quality=75), BLUE, 54, SANS),
    security=(security, dict(noise=2, quality=88), DARK, 44, SANS),
    wood=(wood, dict(noise=5, blur=.8, quality=82), (236, 214, 150), 130, SLAB),
    oak=(oak, dict(noise=2, quality=85), (50, 30, 20), 90, SLAB),
    fabric=(fabric, dict(noise=4, quality=88), LIGHT, 90, SLAB),
    metal=(metal, dict(noise=1.5, quality=90), (30, 30, 34), 70, SANS),
    gradient=(gradient, dict(noise=0, blur=0), LIGHT, 60, SANS),
    gradient_jpeg=(gradient, dict(noise=0, blur=0, quality=70), LIGHT, 60, SANS),
    crumpled=(crumpled, dict(quality=80), DARK, 50, SERIF),
    halftone=(halftone, dict(noise=2), LIGHT, 80, ANTON),
    newsprint=(newsprint, dict(), DARK, 34, SERIF),
    vignette=(vignette, dict(quality=85), LIGHT, 60, SANS),
    shadow=(shadow, dict(noise=3.5, quality=70), DARK, 70, SERIF),
    fold=(fold, dict(quality=80), DARK, 60, SERIF),
    night=(brick, dict(noise=9, soft=.6, quality=70), (200, 190, 80), 100, ANTON),
    poor_jpeg=(plain(228, 224, 214), dict(noise=5, quality=35), DARK, 44, SERIF),
    noisy_jpeg=(plain(90, 40, 50), dict(noise=9, quality=60), LIGHT, 90, ANTON),
    card=(plain(206, 70, 60), dict(noise=1, quality=75), LIGHT, 64, SLAB),
    screen=(screen, dict(noise=0, blur=0), (130, 130, 240), 40, SANS),
)


def take(base, noise=3, blur=.5, quality=None, soft=0, seed=1):
    """A scan of a drawing. The compression grid does not start at the corner."""
    if blur:
        base = cv2.GaussianBlur(base, (0, 0), blur)
    if noise:
        rng = np.random.default_rng(seed)
        h, w = base.shape[:2]
        field = (rng.normal(size=(h, w, 1)) + .3 * rng.normal(size=(h, w, 3))).astype(np.float32)
        if soft:
            field = cv2.GaussianBlur(field, (0, 0), soft)
        base = base + field * noise / field.std()
    image = np.clip(np.round(base), 0, 255).astype(np.uint8)
    if quality:
        page = cv2.copyMakeBorder(image, 3, 16, 5, 16, cv2.BORDER_REFLECT)
        page = cv2.imdecode(cv2.imencode(".jpg", page[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1], 1)
        image = page[3:3+h, 5:5+w, ::-1] if noise else page[3:3+image.shape[0], 5:5+image.shape[1], ::-1]
    return np.ascontiguousarray(image)


def printed(background, camera, ink, size, font, h=330, w=1000, lines=("Harbour gypsy 1928", "quick evening ferry")):
    """(photo, mask of its ink, mask texture must not come from, the same photo without the text)"""
    base = background(h, w)
    page, ink_only = Sheet(w, h, (0, 0, 0)), Sheet(w, h, (0, 0, 0))
    page.base = base.copy()
    top = h * (.48 if size < 100 else .6) - size * .2
    for i, line in enumerate(lines[:2 if size < 75 else 1]):
        for sheet, colour in ((page, ink), (ink_only, (1, 1, 1))):
            sheet.text(70, top + i * size * 1.55, line, font, size, colour)
    alpha = ink_only.base[..., 0]
    if camera.get("blur", .5):
        alpha = cv2.GaussianBlur(alpha, (0, 0), camera.get("blur", .5))
    k = 2 * int(np.ceil(max(1.6, .054 * size))) + 1        # As wide as paint.erase_mask() makes it
    mask = cv2.dilate((alpha > .1).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) * 255
    return take(page.base, **camera), mask, cv2.dilate(mask, np.ones((3, 3), np.uint8)), take(base, **camera)
