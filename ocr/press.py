"""How ink sits on a page: sharpness, sharpening halos, strength and the variation inside strokes.

The words already on the page are printed again and compared with what is there. Comparing whole
words by their frequencies and totals needs no perfect alignment.
"""
from collections import OrderedDict
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import camera

LUMA = camera.LUMA
LAGS = (1, 2, 3, 5)
_studies = OrderedDict()


known = []                                     # Presses measured so far: camera, font, look, press


def study(image, avoid):
    """The camera and compression of a page, measured once per page."""
    h, w = image.shape[:2]
    key = (h, w, hash(image[::max(1, h // 97), ::max(1, w // 89)].tobytes()),
           hash(avoid[::max(1, h // 61), ::max(1, w // 67)].tobytes()))
    if key not in _studies:
        _studies[key] = camera.study(image, avoid)
        while len(_studies) > 4:
            _studies.popitem(last=False)
    return _studies[key]


@dataclass
class Press:
    """What to do to clean letters. Sizes are in page pixels, variation in brightness levels."""
    blur: tuple = (0.0, 0.0, 0.0)              # Variances along x, across, along y
    halo: float = 0.0                          # Overshoot of a sharpening filter
    reach: float = 1.3                         # and its radius
    strength: float = 1.0                      # Darkness compared with the measured ink colour
    gain: float = 1.0                          # Heavier or lighter strokes than the font
    colour: np.ndarray = None                  # Ink before compression washed it out
    fine: float = 0.0                          # Noise in the ink
    coarse: float = 0.0                        # Mottling: uneven toner, dry ink
    grain: float = 2.0                         # and its size
    through: float = 0.0                       # Share of the paper's own texture that shows
    rough: bool = False                        # Paper with a texture of its own, such as wood
    tones: tuple | None = None                 # Ink and paper of a page with only two colours
    ragged: float = .12                        # Roughness of their edges
    cells: tuple | None = None                 # Its larger pixels if it was enlarged, see enlarged()
    smear: float | None = None                 # Blur after a photocopy drove ink to black, if it is one
    wear: tuple = (0.0, 2.0)                   # Share of the ink that is missing, and size of the holes
    camera: object = field(default=None, repr=False)

    @property
    def exact(self):
        """True for screenshots and faxes, where letters repeat pixel by pixel."""
        clean = self.camera.noise is None and self.camera.jpeg is None and max(self.blur) < .12
        return clean or self.tones is not None and self.smear is None

    def shape(self, alpha):
        """Blur, thicken and sharpen coverage. Halos fall below 0 and above 1."""
        xx, xy, yy = self.blur
        if max(xx, yy) > .0025:
            if abs(xx - yy) + abs(xy) < .02 * (xx + yy):
                alpha = cv2.GaussianBlur(alpha, (0, 0), float(np.sqrt((xx + yy) / 2)))
            else:
                r = int(np.ceil(3.2 * np.sqrt(max(xx, yy)))) + 1
                y, x = np.mgrid[-r:r+1, -r:r+1]
                a, b, c = np.linalg.inv([[xx + .02, xy], [xy, yy + .02]])[[0, 0, 1], [0, 1, 1]]
                kernel = np.exp(-.5 * (a * x * x + 2 * b * x * y + c * y * y))
                alpha = cv2.filter2D(alpha, -1, (kernel / kernel.sum()).astype(np.float32),
                                     borderType=cv2.BORDER_CONSTANT)
        if self.gain < 1 and not self.tones:   # Thinner strokes, but no paler in the middle
            alpha = np.clip(alpha - 2 * (1 - self.gain) * (1 - alpha), 0, 1)
        else:
            alpha = np.clip(alpha * self.gain, 0, 1.3 if self.tones else 1)
        if self.halo:
            alpha = alpha + self.halo * (alpha - cv2.GaussianBlur(
                alpha, (0, 0), self.reach, borderType=cv2.BORDER_CONSTANT))
        return alpha

    @property
    def pad(self):
        return 3.2 * float(np.sqrt(max(self.blur[0], self.blur[2]))) + (3 * self.reach if self.halo else 0) + 2

    def worn(self, alpha, seed):
        """Take away as much ink as the neighbours have lost."""
        share, size = self.wear
        if not share:
            return alpha
        blur = 0.0 if self.tones else float(np.sqrt((self.blur[0] + self.blur[2]) / 2))
        return alpha * holes(alpha.shape, share, size, seed, blur)

    def vary(self, paper, axis, seed, share=1.0):
        """Variation to add to ink of one colour. `axis` is the way from ink to paper."""
        h, w = paper.shape[:2]
        out = np.zeros((h, w, 3), np.float32)
        rng = np.random.default_rng((*seed, 5))
        if self.through and share == 1:
            soft = cv2.GaussianBlur(paper, (0, 0), 6)
            out += self.through * (paper - soft)
        if self.fine:
            noise = self.camera.raw if self.camera and self.camera.noise else None
            if noise is not None:
                field_ = noise.field(h, w, seed)
                out += field_ * (self.fine * share / max(noise.mixed, 1e-3))
            else:
                field_ = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), .6)
                out += (field_ / max(field_.std(), 1e-6) * self.fine * share)[..., None]
        if self.coarse and share == 1:
            pad = int(4 * self.grain)
            slow = cv2.GaussianBlur(rng.normal(size=(h + 2 * pad, w + 2 * pad)).astype(np.float32),
                                    (0, 0), self.grain)[pad:pad+h, pad:pad+w]
            slow *= self.coarse * 2 * np.sqrt(np.pi) * self.grain    # Back to unit strength first
            out += slow[..., None] * (axis / max(abs(float(axis @ LUMA)), 20)).astype(np.float32)
        return out


def holes(shape, share, size, seed, blur=0.0):
    """What is left of ink, 0 to 1, when a share of it is missing in patches of a size.

    The ink was lost before the page was scanned, so the scanner's `blur` softens the gaps too.
    """
    h, w = shape
    pad = int(4 * size) + 1
    rng = np.random.default_rng((*seed, 11))
    field_ = cv2.GaussianBlur(rng.normal(size=(h + 2 * pad, w + 2 * pad)).astype(np.float32), (0, 0), size)
    field_ = field_[pad:pad+h, pad:pad+w] * (2 * np.sqrt(np.pi) * size)     # Back to unit strength
    steps = np.linspace(-4, 4, 400)
    level = steps[np.searchsorted(np.cumsum(np.exp(-steps ** 2 / 2)) / np.exp(-steps ** 2 / 2).sum(), share)]
    cut = lambda level: np.clip((field_ - level) * .8 * size + .5, 0, 1).astype(np.float32)
    if blur < .3:
        return cut(level)
    best = None                                # Blur closes small gaps, so more of them are needed
    for more in np.arange(0, 1.3, .1):
        soft = cv2.GaussianBlur(cut(level + more), (0, 0), blur)
        gap = abs((soft < .5).mean() - share)
        if best is None or gap < best[0]:
            best = gap, soft
    return best[1]


def wear(pairs, blur=0.0):
    """Share of the ink that is missing inside strokes and the size of the gaps.

    `pairs` are (printed, drawn) coverage of the same words, both blurred alike. A slightly wrong
    font or position also leaves strokes uncovered, but then as much ink lies outside the drawing.
    Wear only takes away.
    """
    inner = gone = whole = extra = touched = 0
    turns = np.zeros(2)
    kept = []
    for seen, drawn in pairs:
        pad = 3
        wide = cv2.copyMakeBorder(seen.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        score = cv2.matchTemplate(wide, drawn.astype(np.float32), cv2.TM_CCORR)
        _, _, _, (dx, dy) = cv2.minMaxLoc(score)
        seen = wide[dy:dy+drawn.shape[0], dx:dx+drawn.shape[1]]
        soft = cv2.blur(seen, (3, 3))
        # Compare with the best nearby pixel, so that a stroke a little to the side is not a gap.
        core = drawn > .8 * max(drawn.max(), .5)
        side = 3 + 2 * int(.015 * drawn.shape[0])
        near, over = (cv2.dilate(m, np.ones((side, side), np.uint8)) for m in (seen, drawn))
        lost = core & (near < .35) & (soft < .3)
        inner, gone = inner + core.sum(), gone + lost.sum()
        bare = core & (seen < .45)             # The gaps with their rims
        whole += bare.sum()
        extra += ((soft > .6) & (over < .35)).sum()
        touched += lost.sum() > .01 * core.sum()
        kept.append((core, bare))
        for axis in (0, 1):
            a, b = (np.moveaxis(m, axis, 0) for m in (core, bare))
            both = a[1:] & a[:-1]
            turns += ((b[1:] ^ b[:-1])[both].sum(), both.sum())
    if inner < 200:
        return 0.0, 2.0
    if extra > .35 * gone or touched < .4 * len(kept) or gone < .015 * inner:
        return 0.0, 2.0
    share = min(whole / inner, 3 * gone / inner, .2)
    goal, best = turns[0] / max(turns[1], 1), None
    for size in (1.0, 1.5, 2.2, 3.2, 4.8):
        made = holes((256, 256), share, size, (7,), blur) < (.35 if blur < .3 else .45)
        rate = ((made[1:] ^ made[:-1]).mean() + (made[:, 1:] ^ made[:, :-1]).mean()) / 2
        if best is None or abs(np.log((rate + 1e-3) / (goal + 1e-3))) < best[0]:
            best = (abs(np.log((rate + 1e-3) / (goal + 1e-3))), size)
    return float(share), best[1]


def tones(crop):
    """The usual dark and light of a crop of dark print on light paper."""
    flat = crop.reshape(-1, 3).astype(np.float32)
    grey = flat @ LUMA
    middle = (np.percentile(grey, .5) + np.percentile(grey, 95)) / 2
    ink = grey < middle
    if not ink.any() or ink.mean() > .5:
        return None
    dark = flat[ink][grey[ink] <= np.percentile(grey[ink], 25)]
    return np.median(dark, 0).astype(np.float32), np.median(flat[~ink], 0).astype(np.float32)


def smoothed(level):
    """Whether a crop, as ink from 0 to 1, is what a little blur makes of plain black and white."""
    solid, total = (level > .5).astype(np.float32), max(float(level.sum()), 1.0)
    best = 1.0
    for blur in (.3, .4, .5, .6, .7, .85, 1.0):
        soft = cv2.GaussianBlur(solid, (0, 0), blur)
        soft *= float((soft * level).sum() / max((soft * soft).sum(), 1e-3))
        best = min(best, float(np.abs(soft - level).sum()) / total)
    return best < .08


def photocopy(crop):
    """Whether ink and paper of a crop were driven to black and white, and whether it has specks."""
    flat = crop.reshape(-1, 3).astype(np.float32)
    grey = flat @ LUMA
    ink = grey < 128
    if ink.sum() < 100 or np.ptp(flat, axis=1).mean() > 4:
        return False, False
    if (grey[ink] < 30).mean() < .3 or (grey[~ink] > 249).mean() < .75:
        return False, False
    marks = (crop.astype(np.float32) @ LUMA < 215).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(marks)
    small = stats[:, 4] < .02 * np.percentile(stats[1:, 3], 95) ** 2 + 6
    return True, bool(small[1:].sum() > .5 * (~small[1:]).sum() + 4)


def edges(level):
    """Where noise may push coverage over the threshold: at letters, not as dots in the paper beside them."""
    return np.clip(level / .2, 0, 1)


def copy(level, rough, smear, seed):
    """Coverage as a photocopier leaves it: rough outlines, hard contrast, a little blur."""
    noise = cv2.GaussianBlur(np.random.default_rng(seed).normal(size=level.shape).astype(np.float32), (0, 0), .8)
    level = np.clip((level + noise / max(noise.std(), 1e-6) * rough * edges(level) - .5) * 3 + .5, 0, 1)
    return cv2.GaussianBlur(level, (0, 0), smear) if smear else level


def _frequencies(shape):
    return np.meshgrid(np.fft.fftfreq(shape[1]), np.fft.fftfreq(shape[0]))


def _soft(power):
    return np.fft.ifftshift(cv2.GaussianBlur(np.fft.fftshift(power).astype(np.float32), (0, 0), 1.2))


def fit_optics(pairs, noise, spectrum, halos=(0, .25, .5, .8, 1.2)):
    """Blur and halo that turn sharp coverage into the printed one, or None if nothing fits.

    `pairs` are (printed, sharp) coverage of the same words. Position does not matter, because
    only the strength of each frequency is compared.
    """
    h = cv2.getOptimalDFTSize(max(a.shape[0] for a, _ in pairs))
    w = cv2.getOptimalDFTSize(max(a.shape[1] for a, _ in pairs))
    seen, drawn, area = 0, 0, 0
    for a, b in pairs:
        seen = seen + np.abs(np.fft.fft2(a, (h, w))) ** 2
        drawn = drawn + np.abs(np.fft.fft2(b, (h, w))) ** 2
        area += (a != 0).sum()
    fx, fy = _frequencies((h, w))
    floor = area * noise ** 2
    if spectrum is not None:
        shape = np.fft.ifftshift(cv2.resize(np.fft.fftshift(spectrum ** 2).astype(np.float32), (w, h)))
        floor = floor * shape / shape.mean()
    seen, drawn = np.sqrt(np.maximum(_soft(seen - floor), 0)), np.sqrt(_soft(drawn))
    good = np.flatnonzero((drawn > .01 * drawn.max()) & (np.hypot(fx, fy) > .01))
    if len(good) < 40:
        return None
    if len(good) > 3000:                       # The same few thousand frequencies every time
        good = good[np.linspace(0, len(good) - 1, 3000).astype(int)]
    fx, fy, seen, drawn = (m.ravel()[good] for m in (fx, fy, seen, drawn))
    turn = -2 * np.pi ** 2
    slow = np.hypot(fx, fy) < .06              # Strength is settled where blur does nothing
    slow = slow if slow.sum() > 8 else np.ones(len(fx), bool)

    def miss(xx, xy, yy, halo=0.0, reach=1.0):
        far = fx * fx + fy * fy
        made = drawn * np.exp(turn * (xx * fx * fx + 2 * xy * fx * fy + yy * fy * fy)) * \
            (1 + halo * (1 - np.exp(turn * reach ** 2 * far)))
        k = (made[slow] @ seen[slow]) / max(made[slow] @ made[slow], 1e-9)
        return float(np.abs(made * np.clip(k, .7, 1.4) - seen).sum() / seen.sum())

    def best(options):
        return min((miss(*o) * (1.1 if len(o) > 3 and o[3] else 1), o) for o in options)
    sizes = np.array([0, .25, .35, .45, .55, .65, .75, .85, 1, 1.15, 1.35, 1.6, 1.9, 2.3, 2.8, 3.4, 4.2]) ** 2
    cost, found = best([(v, 0.0, v, h, r) for v in sizes for h in halos
                        for r in ((1.0, 1.5, 2.4) if h else (1.0,))])
    halo, reach = found[3:]
    # Motion blurs in one direction only.
    ovals = [(m + (o - m) * c * c, (o - m) * c * s_, m + (o - m) * s_ * s_, halo, reach)
             for m in sizes[sizes <= found[0] + .01][-7:] for o in sizes if o > 1.7 * m + .3
             for c, s_ in ((np.cos(t), np.sin(t)) for t in np.arange(8) * np.pi / 8)]
    if ovals:
        other, oval = best(ovals)
        if other < .85 * cost:
            found = oval
    return tuple(float(v) for v in found[:3]), float(halo), float(reach)


def overshoot(shapes):
    """How far the paper right beside letters goes past the paper further away, in ink units."""
    rings = [[] for _ in range(5)]
    for alpha in shapes:
        near = (alpha > .3).astype(np.uint8)
        for i in range(8):
            wider = cv2.dilate(near, np.ones((3, 3), np.uint8))
            if i in (1, 2, 3):
                rings[i - 1].append(alpha[(wider > 0) & (near == 0)])
            elif i > 5:
                rings[3].append(alpha[(wider > 0) & (near == 0)])
            near = wider
    near = [float(np.mean(np.concatenate(r))) for r in rings[:3] if sum(map(len, r)) > 20]
    far = float(np.mean(np.concatenate(rings[3]))) if sum(map(len, rings[3])) > 20 else 0.0
    return max(0.0, far - min(near)) if near else 0.0


def variation(luma, calm):
    """How much brightness differs between ink pixels some steps apart along a stroke.

    `calm` is smoothed coverage. Along the middle of a stroke the outline does not matter, so what
    is left is noise and uneven ink. Returns a variance for each of LAGS, and the pixels compared.
    """
    ink = calm[calm > .3]
    if len(ink) < 30:
        return np.full(len(LAGS), np.nan), np.zeros(len(LAGS))
    solid = calm > .78 * np.percentile(ink, 95)
    out, many = [], []
    for lag in LAGS:
        steps = []
        for m, c, s in ((luma, calm, solid), (luma.T, calm.T, solid.T)):
            side = np.pad(c, ((0, 0), (1, 1)), "edge")
            ridge = s & (c > side[:, :-2] - .04) & (c > side[:, 2:] - .04)
            both = ridge[lag:] & ridge[:-lag] & (np.abs(c[lag:] - c[:-lag]) < .05)
            steps.append((m[lag:] - m[:-lag])[both])
        steps = np.concatenate(steps)
        many.append(len(steps))
        out.append(.5 * (1.4826 * float(np.median(np.abs(steps)))) ** 2 if len(steps) > 20 else np.nan)
    return np.array(out), np.array(many, float)


def split(excess, noise):
    """Explain variation by noise with the page's spectrum plus blotches. Returns (fine, coarse, size)."""
    steps = np.array(LAGS, float)
    if noise is not None:
        power = noise.spectrum ** 2 / (noise.spectrum ** 2).sum()
        line = np.fft.ifft(power.sum(0)).real
        quick = 1 - line[list(LAGS)] / line[0]
    else:
        quick = 1 - np.exp(-steps ** 2 / (4 * .6 ** 2))
    known = ~np.isnan(excess)
    if not known.any():
        return 0.0, 0.0, 2.0
    best = None
    for size in (1.2, 2.0, 3.5):
        slow = 1 - np.exp(-steps ** 2 / (4 * size ** 2))
        for use in ((1, 1), (1, 0), (0, 1)):
            m = np.stack([quick * use[0], slow * use[1]], 1)[known]
            c = np.linalg.lstsq(m, excess[known], rcond=None)[0]
            if (c < 0).any():
                continue
            miss = np.abs(m @ c - excess[known]).sum()
            if best is None or miss < best[0] - 1e-6:
                best = (miss, *np.sqrt(c), size)
    return best[1:] if best else (0.0, 0.0, 2.0)


def ragged(seen, alphas, size, blurs=(.4, .7, 1.0, 1.4), gains=(.8, .9, 1.0, 1.1, 1.25)):
    """How to turn soft coverage into the rough outlines of a two-tone page.

    `seen` are the printed words as 0 and 1. Returns (blur, gain, roughness) that give as much ink
    and as many steps along the outline.
    """
    def features(shapes):
        ink = sum(s.sum() for s in shapes)
        edge = [sum(np.abs(np.diff(s, axis=a)).sum() for s in shapes) for a in (0, 1)]
        spots = sum(np.abs(s - cv2.medianBlur(s.astype(np.uint8), 3)).sum() for s in shapes)
        return np.array([ink, *edge, 2 * spots + .05 * edge[0]], float)
    goal, best = features(seen), None
    rng = np.random.default_rng(3)
    fields = [cv2.GaussianBlur(rng.normal(size=a.shape).astype(np.float32), (0, 0), .8) for a in alphas]
    for blur in blurs:
        if blur > .45 * size:
            break
        soft = [cv2.GaussianBlur(a, (0, 0), blur) if blur else a for a in alphas]
        for gain in gains:
            for rough in (0, .05, .1, .15, .2, .28):
                made = [(a * gain + f / f.std() * rough * edges(a) > .5).astype(np.float32) for a, f in zip(soft, fields)]
                miss = np.abs(np.log((features(made) + 1) / (goal + 1))).sum()
                if best is None or miss < best[0]:
                    best = (miss, blur, gain, rough)
    return best[1:]


def two_tones(crop):
    """(dark, light) if a crop holds nothing but two colours, as in a fax."""
    flat = crop.reshape(-1, 3).astype(np.int32)
    grey = flat.sum(1)
    low, high = np.percentile(grey, (.5, 99.5))
    if high - low < 200:
        return None
    dark, light = (np.median(flat[m], 0) for m in (grey < (low + high) / 2, grey >= (low + high) / 2))
    near = np.minimum(np.abs(flat - dark).max(1), np.abs(flat - light).max(1)) < 7
    return (dark.astype(np.float32), light.astype(np.float32)) if near.mean() > .985 else None


def _spread(n, step, start, count, kind):
    """How n pixels are made from `count` larger ones: weights (n, count)."""
    at = (np.arange(n) + .5 - start) / step
    out, rows = np.zeros((n, count), np.float32), np.arange(n)
    if kind == "nearest":
        out[rows, np.clip(np.floor(at).astype(int), 0, count - 1)] = 1
        return out
    low = np.floor(at - .5).astype(int)
    t = at - .5 - low
    if kind == "linear":
        parts = (0, 1 - t), (1, t)
    else:
        near, far = (lambda x: 1.25 * x ** 3 - 2.25 * x ** 2 + 1), (lambda x: -.75 * (x ** 3 - 5 * x ** 2 + 8 * x - 4))
        parts = (-1, far(1 + t)), (0, near(t)), (1, near(1 - t)), (2, far(2 - t))
    for k, share in parts:
        np.add.at(out, (rows, np.clip(low + k, 0, count - 1)), share)
    return out


def _lattice(n, step, start, corner):
    """Where the first larger pixel starts and how many cover n pixels from page position `corner`."""
    first = (start - corner) % step - 2 * step
    return first, int((n - first) / step) + 3


def _pitch(profile, shift):
    """Candidates (step, start) for the size and place of larger pixels, from the regular edges they leave."""
    n = len(profile)
    profile = profile.astype(np.float32)
    profile = (profile - cv2.blur(profile[None], (15, 1))[0]) * np.hanning(n)
    size = 8 * n
    wave = np.fft.rfft(profile, size)
    f = np.arange(len(wave)) / size
    strong = np.abs(wave) * ((f > 1 / 8.5) & (f <= .5 + 1e-9 if shift else f < 1 / 1.4))
    usual, out = np.median(np.abs(wave)[f > 1 / 8.5]), []
    for _ in range(2):
        k = int(strong.argmax())
        step = 1 / f[k]
        if strong[k] > 6 * usual:
            start = -np.angle(wave[k]) / (2 * np.pi) * step + .5 * (not shift)
            out += [(step, start % step), (step, (start + step / 2) % step)]
        strong[max(0, k - 24):k+25] = 0
    return out


def enlarged(image, box, dark, light):
    """The larger pixels of a two-tone page that was enlarged and maybe smoothed, or None.

    Returns (step, start) along x and along y, how it was enlarged, the blur after that, and how
    dark the ink came out. The page is rebuilt from black and white cells; only a page that really
    was made that way comes out the same.
    """
    x0, y0, x1, y1 = box
    a, b = max(0, x0 - 400), max(0, y0 - 400)
    axis = np.float32(dark - light)
    level = lambda m: (m.astype(np.float32) - light) @ (axis / float(axis @ axis))
    wide = level(image[b:y1+400, a:x1+400])
    ways = []
    for along in (1, 0):
        found = []
        for order in (2, 1):
            steps = np.abs(np.diff(wide, order, axis=along)).sum(1 - along)
            found += _pitch(np.concatenate([[0], steps, [0] * (order == 2)]), order == 1)
        corner = a if along else b
        ways.append([(step, (start + corner) % step) for step, start in found])
    if not all(ways):
        return None
    seen = np.clip(level(image[y0:y1, x0:x1]), 0, 1.2)
    seen = seen[:, :700]
    h, w = seen.shape
    total, best = float(seen.sum()), None
    if total < 20:
        return None
    for sx, ox in ways[0]:
        for sy, oy in ways[1]:
            if not .45 < sx / sy < 2.2:
                continue
            (left, nx), (top, ny) = _lattice(w, sx, ox, x0), _lattice(h, sy, oy, y0)
            small = _cells(seen, sx, sy, ox, oy, x0, y0)
            for kind in ("nearest", "linear", "cubic"):
                made = _spread(h, sy, top, ny, kind) @ small @ _spread(w, sx, left, nx, kind).T
                for blur in (0, .35, .5, .7, .9, 1.2):
                    soft = np.clip(cv2.GaussianBlur(made, (0, 0), blur) if blur else made, 0, 1)
                    gain = float(np.clip((soft * seen).sum() / max((soft * soft).sum(), 1e-3), .7, 1.4))
                    miss = float(np.abs(soft * gain - seen).sum()) / total
                    if best is None or miss < best[0]:
                        best = miss, (sx, ox, sy, oy, kind, blur, gain)
    return best[1] if best and best[0] < .2 else None


def _cells(seen, sx, sy, ox, oy, x, y):
    """Black (1) or white (0) of the larger pixels of a crop whose corner is at page position (x, y)."""
    h, w = seen.shape
    (left, nx), (top, ny) = _lattice(w, sx, ox, x), _lattice(h, sy, oy, y)
    across = np.float32(left + (np.arange(nx) + .5) * sx - .5)
    down = np.float32(top + (np.arange(ny) + .5) * sy - .5)
    at = cv2.remap(np.float32(seen), np.repeat(across[None], ny, 0), np.repeat(down[:, None], nx, 1),
                   cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return (at > .5).astype(np.float32)


def shrink(level, cells, x, y):
    """Average coverage within each of the larger pixels."""
    sx, ox, sy, oy = cells[:4]

    def share(n, step, start, corner):
        first, count = _lattice(n, step, start, corner)
        low, high = first + np.arange(count) * step, first + (np.arange(count) + 1) * step
        at = np.arange(n)
        inside = np.minimum(high[:, None], at + 1) - np.maximum(low[:, None], at)
        return np.maximum(inside, 0).astype(np.float32) / np.float32(step)
    return share(level.shape[0], sy, oy, y) @ np.float32(level) @ share(level.shape[1], sx, ox, x).T


def coarse(level, cells, rough, x, y):
    """Coverage as black (1) and white (0) larger pixels with ragged outlines."""
    small = shrink(level, cells, x, y)
    noise = cv2.GaussianBlur(np.random.default_rng((x, y)).normal(size=small.shape).astype(np.float32), (0, 0), .8)
    return (small + noise / max(noise.std(), 1e-6) * rough * edges(small) > .5).astype(np.float32)


def enlarge(level, cells, rough, x, y):
    """Coverage as an enlarged fax shows it: ragged steps of its larger pixels, then their smoothing."""
    sx, ox, sy, oy, kind, blur, gain = cells
    h, w = level.shape
    small = coarse(level, cells, rough, x, y)
    (left, nx), (top, ny) = _lattice(w, sx, ox, x), _lattice(h, sy, oy, y)
    made = _spread(h, sy, top, ny, kind) @ small @ _spread(w, sx, left, nx, kind).T
    return np.clip(cv2.GaussianBlur(made, (0, 0), blur) if blur else made, 0, 1) * gain
