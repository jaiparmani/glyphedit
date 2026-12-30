"""Give a new picture the look of the scan or photo it is put on.

Everything is measured from the page: its light, paper, ink, softness, print dots, grain and
compression. Pages without grain and blur, such as screenshots, get the clean picture.
"""
import dataclasses
from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np
from PIL import Image

from ocr import camera

from .model import affine, sides
from .place import depth, rise

LUMA = camera.LUMA
GAMMA = 2.2
SHARP = .52                                    # Edges narrower than this never saw a lens


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma) if sigma > .15 else image


def _grow(box, by, shape):
    x0, y0, x1, y1 = box
    return max(0, int(np.floor(x0 - by))), max(0, int(np.floor(y0 - by))), \
        min(shape[1], int(np.ceil(x1 + by))), min(shape[0], int(np.ceil(y1 + by)))


def bounds(quad):
    q = np.asarray(quad, float)
    return *q.min(0), *q.max(0)


# Light on the paper -----------------------------------------------------------------------

@dataclass
class Paper:
    """The colour of the paper around and, by continuing it, underneath a picture."""
    small: np.ndarray
    box: tuple
    k: float
    level: np.ndarray                          # Mean colour underneath the picture
    known: bool

    def at(self, box):
        """Paper colour for every pixel of a page box."""
        x0, y0, x1, y1 = box
        m = np.float32([[1 / self.k, 0, self.box[0] - x0 + .5 / self.k - .5],
                        [0, 1 / self.k, self.box[1] - y0 + .5 / self.k - .5]])
        return cv2.warpAffine(self.small, m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

    def light(self, box):
        """How much brighter or darker the light is than in the middle of the picture."""
        rel = self.at(box) / np.maximum(self.level, 1)
        grey = (rel @ np.float32([1, 1, 1]) / 3)[..., None]
        trust = np.clip((self.level.mean() - 40) / 100, 0, 1)
        return np.clip(1 + (grey + (rel - grey) * trust - 1) * (.4 + .6 * trust), .2, 2.5)


def _spread(values, known, most):
    """Continue known colours over the rest, near ones first."""
    total, sums = known.astype(np.float32), values * known[..., None].astype(np.float32)
    out, done = sums.copy(), total > 0
    reach = 1.5
    while not done.all() and reach < most:
        seen = cv2.GaussianBlur(total, (0, 0), reach)
        fresh = ~done & (seen > .03)
        colour = cv2.GaussianBlur(sums, (0, 0), reach)
        out[fresh] = colour[fresh] / seen[fresh][:, None]
        done |= fresh
        reach *= 1.6
    if not done.all():
        out[~done] = values[known].mean(0) if known.any() else values.mean((0, 1))
    return out


def _through(out, hole, valid):
    """Continue light across a hole along the direction in which both ends agree best.

    Shadows and bends have straight edges, so a shadow that enters on one side leaves on another.
    """
    h, w = hole.shape
    side = int(np.ceil(np.hypot(h, w))) + 2
    best = None
    col = np.arange(side)

    def turned(angle):
        m = cv2.getRotationMatrix2D((w / 2 - .5, h / 2 - .5), angle, 1)
        m[:, 2] += side / 2 - w / 2, side / 2 - h / 2
        ask = lambda a, how: cv2.warpAffine(a, m, (side, side), flags=how)
        full = ask(out, cv2.INTER_LINEAR)
        gap = ask(hole.astype(np.uint8), cv2.INTER_NEAREST) > 0
        good = ask(valid.astype(np.uint8), cv2.INTER_NEAREST) > 0
        rows = np.flatnonzero(gap.any(1))
        first, last = gap[rows].argmax(1), side - 1 - gap[rows][:, ::-1].argmax(1)
        ends = []
        for at, step in ((first, -1), (last, 1)):
            spots = np.clip(at[:, None] + step * np.arange(2, 5), 0, side - 1)
            use = good[rows[:, None], spots].astype(np.float32)[..., None]
            ends.append(((full[rows[:, None], spots] * use).sum(1) / np.maximum(use.sum(1), 1),
                         use.sum(1)[:, 0] > 0))
        return m, full, gap, rows, first, last, ends

    for angle in range(0, 180, 9):
        *_, first, last, ((a, sa), (b, sb)) = turned(angle)
        both = sa & sb
        if both.mean() < .35:
            continue
        size = (last - first + 1.)[both]
        gap = np.abs(np.log(np.maximum(a[both].mean(1), 4)) - np.log(np.maximum(b[both].mean(1), 4)))
        cost = np.average(np.minimum(gap, .5), weights=size) + .03 * (1 - both.mean())
        if best is None or cost < best[0] - .001:
            best = cost, angle
    if best is None:
        return out
    m, full, gap, rows, first, last, ((a, sa), (b, sb)) = turned(best[1])
    a[~sa], b[~sb] = b[~sa], a[~sb]
    keep = sa | sb                             # The rest has no paper at either end
    smooth = lambda v: cv2.GaussianBlur(np.float32(v)[:, None], (1, 15), sigmaX=1, sigmaY=2.5)[:, 0]
    whole = np.maximum(smooth(np.repeat(keep[:, None], 3, 1)), 1e-3)
    a, b = (smooth(v * keep[:, None]) / whole for v in (a, b))
    t = np.clip((col[None] - first[:, None]) / np.maximum(last - first, 1)[:, None], 0, 1)[..., None]
    row = (a[:, None] * (1 - t) + b[:, None] * t).astype(np.float32)
    full[rows[keep]] = np.where(gap[rows[keep]][..., None], row[keep], full[rows[keep]])
    back = cv2.warpAffine(full, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
    out = np.where(hole[..., None], back, out)
    soft = cv2.GaussianBlur(out, (0, 0), 1.5)
    return np.where(hole[..., None], soft, out)


def paper(image, quad, holes=None):
    """Read the paper around and under `quad`. `holes` are the places of printed pictures, which
    are not paper: `quad` itself unless given."""
    q = np.asarray(quad, float)
    box = _grow(bounds(q), np.clip(.35 * max(sides(q)), 48, 700), image.shape)
    for p in holes or []:                      # See past pictures that are in the way
        x0, y0, x1, y1 = bounds(p)
        if x0 < box[2] and y0 < box[3] and x1 > box[0] and y1 > box[1]:
            grown = _grow((x0, y0, x1, y1), 40, image.shape)
            box = *(min(v) for v in zip(box[:2], grown[:2])), *(max(v) for v in zip(box[2:], grown[2:]))
    x0, y0, x1, y1 = box
    k = min(1., 320 / max(x1 - x0, y1 - y0))
    size = max(8, round((x1 - x0) * k)), max(8, round((y1 - y0) * k))
    small = cv2.resize(image[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA).astype(np.float32)

    def filled(quads):
        out = np.zeros(small.shape[:2], np.uint8)
        for p in quads:
            p = (np.asarray(p, float) - (x0, y0)) * (size[0] / (x1 - x0), size[1] / (y1 - y0))
            cv2.fillPoly(out, [np.round(p - .5).astype(np.int32)], 1)
        return out
    spot = filled([q])
    near = cv2.dilate(spot, np.ones((2 * max(3, round(.1 * max(size))) + 1,) * 2, np.uint8))
    inside = cv2.dilate(filled([q] if holes is None else holes), np.ones((5, 5), np.uint8)) > 0
    calm = _blur(small, 1.2 if k > .5 else .7)
    slope = (np.abs(cv2.Sobel(calm, cv2.CV_32F, 1, 0, ksize=1)) +
             np.abs(cv2.Sobel(calm, cv2.CV_32F, 0, 1, ksize=1))).max(2) / 2
    # Light changes slowly. Print has edges, which split the page into areas.
    free = (slope < 5) & ~inside
    count, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    if count < 2:
        level = small.reshape(-1, 3).mean(0)
        return Paper(np.full_like(small, level), box, k, level, False)
    votes = np.bincount(labels[(near > 0) & free], minlength=count).astype(float)
    votes += .1 * np.bincount(labels[free], minlength=count)
    votes[0] = 0
    sheet = labels == int(votes.argmax())
    known = cv2.erode(sheet.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if known.sum() < 12:
        known = sheet
    out = _spread(calm, known, max(size))
    out = np.where(known[..., None], cv2.GaussianBlur(out, (0, 0), 1), out).astype(np.float32)
    if inside.any():
        reach = cv2.dilate(known.astype(np.uint8), np.ones((2 * max(4, round(.05 * max(size))) + 1,) * 2,
                                                           np.uint8)) > 0
        out = _through(out, inside, reach & ~inside)
    spot = spot > 0 if spot.any() else np.ones_like(inside)
    return Paper(out, box, k, out[spot].mean(0), bool(sheet.sum() > .02 * sheet.size))


# Print dots -------------------------------------------------------------------------------

@dataclass
class Dots:
    """A print screen: two waves in cycles per pixel, for each colour channel."""
    waves: list
    amount: float = 1.
    soft: float = .7                           # Blur of the dots before a copier raised the contrast
    contrast: float = 0.                       # Steepness of the copier's curve, 0 for none
    span: float = 0.                           # Pixel values between ink and paper that `amount` counts on
    dirt: float = 0.                           # Unevenness before copying: small dots get lost, others grow

    def uneven(self, h, w, seed):
        """What dust and worn toner add before the copier's curve."""
        size = .28 / np.hypot(*next(p for p in self.waves if p)[0])
        rough = cv2.GaussianBlur(np.random.default_rng(seed).normal(size=(h, w)).astype(np.float32), (0, 0), size)
        return rough * (self.dirt / max(float(rough.std()), 1e-6))

    def hard(self, tone, box, channel):
        """Dots for tones from 0 (ink) to 1 (paper), drawn finely and averaged down to pixels."""
        x0, y0, x1, y1 = box
        (a, b), (c, d) = self.waves[channel]
        n = int(np.clip(np.ceil(16 * np.hypot(a, b)), 2, 5))
        u = np.cos(2 * np.pi * np.linspace(0, 1, 128, endpoint=False))
        table = np.sort((u[:, None] + u).ravel())[::16]
        ranks = np.linspace(0, 1, len(table))
        x = x0 + (np.arange((x1 - x0) * n) + .5) / n - .5
        out = np.empty(tone.shape, np.float32)
        for top in range(0, y1 - y0, 128):     # In bands, for memory
            part = tone[max(0, top - 1):top + 129]
            rows = min(128, y1 - y0 - top)
            fine = cv2.resize(part, None, fx=n, fy=n, interpolation=cv2.INTER_LINEAR)
            fine = fine[(top > 0) * n:][:rows * n]
            y = (y0 + top + (np.arange(rows * n) + .5) / n - .5)[:, None]
            # A sum of cosines, split so that only outer products are needed
            wave = np.zeros((rows * n, len(x)), np.float32)
            for p, q in ((a, b), (c, d)):
                e, g = 2 * np.pi * p * x, 2 * np.pi * q * y
                wave += (np.cos(g) * np.cos(e) - np.sin(g) * np.sin(e)).astype(np.float32)
            level = np.interp(fine.ravel(), ranks, table).astype(np.float32).reshape(fine.shape)
            ink = np.clip((level - wave) * 3 + .5, 0, 1)
            out[top:top + rows] = cv2.resize(ink, (len(x) // n, rows), interpolation=cv2.INTER_AREA)
        return out

    def curve(self, x):
        """The copier's contrast."""
        if not self.contrast:
            return x
        low, high = (1 / (1 + np.exp(-self.contrast * (v - .5))) for v in (0, 1))
        return (1 / (1 + np.exp(-self.contrast * (x - .5))) - low) / (high - low)

    def screen(self, tone, box):
        """Turn tones (0 ink, 1 paper) into dots as the page shows them."""
        out = np.empty_like(tone)
        for c in range(3):
            if c and self.waves[c] is self.waves[0] and np.array_equal(tone[..., c], tone[..., 0]):
                out[..., c] = out[..., 0]
                continue
            out[..., c] = _blur(tone[..., c], self.soft)
            if self.waves[c] is not None:
                out[..., c] += self.amount * (_blur(self.hard(tone[..., c], box, c), self.soft) - out[..., c])
            if self.contrast and self.dirt:
                out[..., c] += self.uneven(*tone.shape[:2], (max(0, box[0]), max(0, box[1]), c))
            out[..., c] = self.curve(out[..., c])
        return out


def _middle(image, quad):
    x0, y0, x1, y1 = (int(v) for v in bounds(quad))
    return max(0, x0 + 8), max(0, y0 + 8), min(image.shape[1], x1 - 8), min(image.shape[0], y1 - 8)


def _waves(image, quad, box):
    """(grey print, roughly the two waves of each colour's screen or None, their strength, tiles looked at)."""
    x0, y0, x1, y1 = box
    n = 128
    if x1 - x0 < n or y1 - y0 < n:
        return True, [None], [0], []
    window = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    f = np.fft.fftfreq(n)
    fx, fy = np.meshgrid(f, f)
    radius = np.hypot(fx, fy)
    spots = [(int(y), int(x)) for y in np.linspace(y0, y1 - n, min(6, (y1 - y0) // n + 1))
             for x in np.linspace(x0, x1 - n, min(6, (x1 - x0) // n + 1))]
    waves, strength = [], []
    same = np.array_equal(image[y0:y1:7, x0:x1:7, 0], image[y0:y1:7, x0:x1:7, 2])
    along = np.subtract(quad[1], quad[0])
    for c in range(1 if same else 3):
        tiles = np.stack([image[y:y+n, x:x+n, c] for y, x in spots]).astype(np.float32)
        level = tiles - tiles.mean((1, 2), keepdims=True)
        powers = np.abs(np.fft.fft2(level * window)) ** 2
        found = _peaks(powers.mean(0), fx, fy, radius)
        if found and not _printed_dots(tiles, powers, found[0], fx, fy, radius, along):
            found = None
        waves.append(found and found[0])
        strength.append(found[1] if found else 0)
    return same, waves, strength, spots


def envelope(image, quad, everywhere=False):
    """(how strong print dots are at each pixel, their pitch, corner) around the dotted picture in `quad`, or None.

    Only dots swing along both waves of a screen: rules, words and paper vanish.
    """
    same, waves, strength, _ = _waves(image, quad, _middle(image, quad))
    if not any(waves) or sum(map(bool, waves)) == 1 and not same:
        return None
    c = int(np.argmax(strength))
    pitch = 1 / np.hypot(*waves[c][0])
    pad = max(image.shape) if everywhere else int(6 * pitch + 30)
    x0, y0 = (max(0, int(v) - pad) for v in bounds(quad)[:2])
    x1, y1 = (int(v) + pad for v in bounds(quad)[2:])
    plane = image[y0:y1, x0:x1, c].astype(np.float32)
    plane = plane - _blur(plane, 1.2 * pitch)
    y, x = np.arange(plane.shape[0])[:, None], np.arange(plane.shape[1])[None]
    seen = []
    for a, b in waves[c]:
        turn = np.exp(-2j * np.pi * a * x) * np.exp(-2j * np.pi * b * y)
        seen.append(2 * np.hypot(*(_blur((plane * part).astype(np.float32), .8 * pitch)
                                   for part in (turn.real, turn.imag))))
    return np.minimum(*seen), pitch, (x0, y0)


def find_dots(image, quad, soft, inks=None, noise=0.):
    """The print screen of the picture in `quad`, or None."""
    x0, y0, x1, y1 = box = _middle(image, quad)
    same, waves, strength, spots = _waves(image, quad, box)
    waves = [w and _exact(image[y0:y1, x0:x1, c], w) for c, w in enumerate(waves)]
    if same:
        waves, strength = waves * 3, strength * 3
    if not any(waves) or sum(map(bool, waves)) == 1 and not same:  # Real screens show in most colours
        return None
    c, n = int(np.argmax(strength)), 128
    return _fitted(waves, [image[y:y+n, x:x+n, c].astype(np.float32) for y, x in spots], c, soft,
                   inks and [v[c] for v in inks], noise)


FAINT = .02                                    # Weakest wave of real dots, as a share of the contrast


def _printed_dots(tiles, powers, waves, fx, fy, radius, along):
    """Whether two waves are dots across the picture, and not a grid of lines or a pattern in it."""
    n = len(fx)
    ring = (radius > 1 / 16) & (radius < .47)
    near = [np.minimum(np.hypot(fx - a, fy - b), np.hypot(fx + a, fy + b)) < 1.6 / n for a, b in waves]
    typical = np.array([np.median(p[ring]) for p in powers]) + 1e-3
    seen = np.min([powers[:, m].max(1) / typical for m in near], 0) > 25
    low, high = np.percentile(tiles, (3, 97))
    rel = (tiles - low) / max(high - low, 8)
    middle = rel.mean((1, 2))
    fair = (middle > .15) & (middle < .85)     # Full ink and bare paper show no dots
    # Dots go from paper to ink. Repeated windows, cloth or resizing leave only faint waves.
    swing = 8 / n ** 2 * np.sqrt(np.min([powers[:, m].max(1) for m in near], 0)) / max(high - low, 8)
    if (seen & fair).any() and np.median(swing[seen & fair]) < FAINT:
        return False
    if fair.sum() < 1 or (seen & fair).sum() < .6 * fair.sum() or seen.mean() < .3:
        return False
    angle = np.degrees(np.arctan2(waves[0][1], waves[0][0]) - np.arctan2(along[1], along[0])) % 90
    if min(angle, 90 - angle) > 4:
        return True
    # Upright: lines leave most of the surface in one tone, dots grow and shrink with the picture.
    use = rel[seen & fair]
    sizes = np.array([(t < (t.min() + t.max()) / 2).mean() for t in use])
    return len(use) > 3 and np.ptp(sizes) > .15 and np.median(np.minimum(sizes, 1 - sizes)) > .22


def _exact(plane, waves):
    """Pitch and angle measured over the whole picture, for a square screen."""
    h, w = (min(v, 640) for v in plane.shape)
    top, left = (plane.shape[0] - h) // 2, (plane.shape[1] - w) // 2
    part = plane[top:top+h, left:left+w].astype(np.float32)
    part = (part - _blur(part, 6)) * np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    y, x = np.arange(h), np.arange(w)

    def force(a, b):
        return abs(np.exp(-2j * np.pi * b * y) @ (part @ np.exp(-2j * np.pi * a * x)))
    # Both waves of a square screen follow from one: look for the pair that is strongest together.
    (a, b), (c, d) = waves
    turn = 1 if a * d - b * c > 0 else -1
    pair = lambda a, b: force(a, b) + force(-turn * b, turn * a)
    square = np.hypot(c + turn * b, d - turn * a) < .04 * np.hypot(a, b) + 1 / 128
    if square:
        a, b = (a + turn * d) / 2, (b - turn * c) / 2
    ask = pair if square else force

    def climb(a, b, ask):
        step = 1 / 256
        while step > 2e-5:
            spots = [(a + i * step, b + j * step) for i in (-1, 0, 1) for j in (-1, 0, 1)]
            best = spots[int(np.argmax([ask(*s) for s in spots]))]
            if best == spots[4]:
                step /= 2.5
            a, b = best
        return a, b
    a, b = climb(a, b, ask)
    return [(a, b), (-turn * b, turn * a)] if square else [(a, b), climb(c, d, force)]


def _fitted(waves, tiles, c, soft, inks=None, noise=0.):
    """Strength, softness and copier contrast that turn the old picture's tones into its pixels."""
    low, high = np.percentile(np.stack(tiles), (1, 99))
    period = 1 / np.hypot(*waves[c][0])
    fine = period < 4.3
    if inks and fine:                          # Blurred dots show neither bare paper nor full ink
        low, high = min(low, inks[0]), max(high, inks[1])
    n = tiles[0].shape[0]
    use = []
    for t in tiles:
        x = np.clip((t - low) / max(high - low, 8), 0, 1)
        if .15 < x.mean() < .85:
            use.append((x, _blur(x, max(2., .9 * period))))
    if not use:
        return Dots(waves, 1., soft)
    use = use[:: max(1, len(use) // 5)][:6]
    grain = np.random.default_rng(5).normal(0, fine * noise / max(high - low, 8), (n, n)).astype(np.float32)
    edges, box, inner = np.linspace(-.05, 1.05, 12), (0, 0, n, n), slice(12, n - 12)
    count = lambda x: np.cumsum(np.histogram(np.clip(x[inner, inner], 0, 1), edges)[0]) / (n - 24) ** 2
    levels, best = np.linspace(0, 1, 9), None
    flats = [Dots(waves).hard(np.full((48, 48), v, np.float32), (0, 0, 48, 48), c) for v in levels]
    for contrast in (0,) if fine else (0, 5, 8, 12):  # Fine dots do not survive a copier
        for more in (1., 1.4, 1.8) if contrast else (.6, .8, 1.) if fine else (1.,):
            for amount in (1.,) if contrast else (.15, .3, .45, .7, 1.) if fine else (.4, .7, 1.):
                dots = Dots(waves, amount, soft * more, contrast)
                show = lambda hard, tone: dots.curve(_blur(tone, dots.soft) * (1 - amount) +
                                                     amount * _blur(hard, dots.soft))
                means = np.array([show(h, np.full_like(h, v))[8:-8, 8:-8].mean() for h, v in zip(flats, levels)])
                cost = .012 * (contrast > 0)
                for x, mean in use:
                    tone = np.interp(mean, np.maximum.accumulate(means), levels).astype(np.float32)
                    cost += np.abs(count(show(dots.hard(tone, box, c), tone) + grain) - count(x)).mean() / len(use)
                if best is None or cost < best[0]:
                    best = cost, dots
    dots = best[1]
    if dots.contrast:
        dots.dirt = _dirt(dots, use, flats, levels, c)
    else:                                      # As much swing between ink and paper as the old dots had
        swing = lambda x: (x - _blur(x, 1.2 * period))[inner, inner].std()
        own = [max(swing(x) ** 2 - (noise / max(high - low, 8)) ** 2, 0) ** .5 for x, _ in use]
        made = [swing(_blur(dots.hard(np.clip(mean, 0, 1), box, c), dots.soft)) for _, mean in use]
        ratio = np.median(np.array(own) / np.maximum(made, 1e-3))
        dots.amount, dots.span = float(np.clip(ratio, .7 * dots.amount, 1.5)), float(high - low)
    return dots


def _dirt(dots, use, flats, levels, c):
    """How unevenly the copier saw the dots: the share of their print that is not in the regular waves."""
    n = use[0][0].shape[0]
    f = np.fft.fftfreq(n)
    fy, fx = np.meshgrid(f, f, indexing="ij")
    size, radius = np.hypot(*dots.waves[c][0]), np.hypot(fx, fy)
    band = (radius > .55 * size) & (radius < 1.3 * size)
    peak = np.zeros((n, n), bool)
    for a, b in dots.waves[c]:
        for k in (-1, 1):
            peak |= np.hypot(fx - k * a, fy - k * b) < 2.6 / n
    window = np.outer(np.hanning(n), np.hanning(n))

    def loose(x):
        power = np.abs(np.fft.fft2((x - x.mean()) * window)) ** 2
        return power[band & ~peak].sum() / max(power[band].sum(), 1e-9)

    means = np.maximum.accumulate([dots.curve(_blur(h, dots.soft))[8:-8, 8:-8].mean() for h in flats])
    raw = [_blur(dots.hard(np.interp(m, means, levels).astype(np.float32), (0, 0, n, n), c), dots.soft) for _, m in use]
    seen, steps = np.mean([loose(x) for x, _ in use]), (0, .04, .07, .1, .13, .17)
    tries = [np.mean([loose(some.curve(r + some.uneven(n, n, i))) for i, r in enumerate(raw)])
             for some in (dataclasses.replace(dots, dirt=v) for v in steps)]
    return float(np.interp(seen, np.maximum.accumulate(tries), steps)) if seen > tries[0] + .08 else 0.


def _peaks(power, fx, fy, radius):
    """Two strong waves of one length at a right angle: ([(a, b), (c, d)], strength)."""
    n = len(power)
    use = (radius > 1 / 14) & (radius < .47)
    # Compression leaves peaks of its own on the axes, at multiples of 1/8.
    use &= (np.abs(fx) > 1.5 / n) & (np.abs(fy) > 1.5 / n) | \
        (np.abs(radius * 8 - np.round(radius * 8)) > .15)
    ring = np.round(radius * n).astype(int)
    typical = np.array([np.median(power[ring == r]) if (ring == r).any() else np.inf
                        for r in range(ring.max() + 1)])
    ratio = np.where(use, power / np.maximum(typical[ring], 1e-3), 0)
    y, x = np.unravel_index(ratio.argmax(), ratio.shape)
    if ratio[y, x] < 60:
        return None

    def exact(y, x):
        cells = [(y + i) % n for i in (-1, 0, 1)], [(x + i) % n for i in (-1, 0, 1)]
        part = power[np.ix_(*cells)]
        step = np.array([-1, 0, 1]) / n
        return np.array([fx[y, x] + (part.sum(0) * step).sum() / part.sum(),
                         fy[y, x] + (part.sum(1) * step).sum() / part.sum()])
    first = exact(y, x)
    side = np.hypot(fx - -first[1], fy - first[0]) < 2.5 / n
    if not side.any() or ratio[side].max() < 20:
        return None
    second = exact(*np.unravel_index(np.where(side, ratio, 0).argmax(), ratio.shape))
    return [tuple(first), tuple(second)], float(ratio[y, x])


# The page's look --------------------------------------------------------------------------

@dataclass
class Look:
    """How the page renders a picture in one place."""
    clean: bool                                # Exact pixels: nothing to imitate
    paper: Paper
    white: np.ndarray
    black: np.ndarray
    grey: float                                # 1 when only one ink was used
    neutral: bool                              # The file itself has no colour
    soft: float
    camera: camera.Camera
    origin: tuple                              # Where the crop the camera saw begins
    dots: Dots | None = None
    reach: tuple | None = None                 # Darkest and lightest tone of a fine print screen
    cast: float = 1.                           # How much of the paper's tint light greys take on
    fine: tuple | None = None                  # (brightness, finest grain) of the picture that was here
    seed: int = 7

    @cached_property
    def grain(self):
        """Noise to add before compression, never more colourful than the page: coarse compression
        turns the little that is missing into blotches."""
        raw, grey = self.camera.raw, np.outer(np.ones(3, np.float32), LUMA)
        have, seen = (np.linalg.norm(m - grey @ m) for m in (raw.mix, self.camera.noise.mix))
        # Fine compression keeps strong colour noise as it is, so it needs what was there before
        fine = np.clip((self.camera.jpeg.quality - 76) / 8, 0, 1) * np.clip((seen - .5) / .5, 0, 1) \
            if self.camera.jpeg else 0.
        k = min(1., (1 + .8 * fine) * seen / max(have, 1e-6))
        # What coarse compression swallows needs no making up for beyond this
        most = 1.6 * np.interp(raw.level, self.camera.noise.level, self.camera.noise.strength)
        raw = dataclasses.replace(raw, strength=np.minimum(raw.strength, most))
        raw = dataclasses.replace(raw, mix=grey @ raw.mix + k * (raw.mix - grey @ raw.mix))
        return _tuned(raw, self.camera.jpeg, self.fine) if self.fine else raw

    def moved(self, image, quad, holes):
        """The same inks under the light, and on the paper, of another place."""
        now = paper(image, quad, holes)
        change = now.level / np.maximum(self.paper.level, 1) if now.known and self.paper.known and \
            now.level.mean() > 95 else np.ones(3)
        return dataclasses.replace(self, paper=now, white=np.minimum(self.white * change, 255), dots=self.dots)

    def tone(self, rgb, light):
        """Print a picture: its white becomes paper, its black becomes ink, under the page's light."""
        x = rgb.astype(np.float32) / 255
        if self.grey > 0:
            y = (x @ LUMA)[..., None]
            x = x + (y - x) * self.grey
        ink, sheet = ((v / 255) ** GAMMA for v in (self.black, self.white))
        if self.reach:
            low, high = self.reach             # Dots cover a share of the paper
            return ((self.black + (self.white - self.black) * (low + (high - low) * x)) * light).astype(np.float32)
        if self.cast < 1:                      # Only bare paper has all of its tint
            bare = np.clip((x.min(-1, keepdims=True) - .9) / .1, 0, 1)
            even = float(self.white @ LUMA / 255) ** GAMMA
            sheet = even + (sheet - even) * (self.cast + (1 - self.cast) * bare * bare * (3 - 2 * bare))
        out = np.power(ink + (sheet - ink) * np.power(np.maximum(x, 0), GAMMA), 1 / GAMMA) * 255
        return (out * light).astype(np.float32)

    def develop(self, clean, box, amount=None):
        """Add grain and compression. `amount` is the share of the grain at each pixel."""
        if self.clean:
            return np.clip(clean, 0, 255)
        x, y = box[0] - self.origin[0], box[1] - self.origin[1]
        cam, out = self.camera, clean.astype(np.float32)
        if cam.noise is not None:
            grain = self.grain.on(out, (self.seed, max(0, box[0]), max(0, box[1])))
            out = out + (grain if amount is None else grain * amount[..., None])
        out = cam.jpeg.apply(out, x, y) if cam.jpeg else np.clip(out, 0, 255)
        if self.neutral:
            out = np.repeat((out @ LUMA)[..., None], 3, 2)
        return out


def softness(image):
    """Blur of the sharpest marks: how much a known extra blur flattens strong edges."""
    grey = image.astype(np.float32) @ LUMA
    def slope(sigma):
        g = _blur(grey, sigma)
        return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)) / 2
    a, b = slope(.6), slope(1.2)
    top = (a >= cv2.dilate(a, np.ones((3, 3), np.uint8)) - 1e-3) & (a > max(10, np.percentile(a, 97)))
    if top.sum() < 40:
        return None
    ratio = np.maximum(a[top] / np.maximum(b[top], 1e-3), 1.0001)
    s = (1.44 - ratio ** 2 * .36) / (ratio ** 2 - 1)
    return float(np.sqrt(np.clip(np.percentile(s, 60), .09, 9)))


def _flat(image, quad=None):
    """The share of pixels, outside `quad`, that equal the next ones exactly, as only drawn pages have."""
    same = ((image[1:, 1:] == image[:-1, 1:]) & (image[1:, 1:] == image[1:, :-1])).all(2)
    if quad is not None:
        beside = np.ones(same.shape, np.uint8)
        cv2.fillPoly(beside, [np.round(quad).astype(np.int32)], 0)
        beside = cv2.erode(beside, np.ones((9, 9), np.uint8), borderValue=1) > 0
        same = same[beside] if beside.sum() > 2000 else same[:0]
    return float(same.mean()) if same.size else 0.


def _camera(crop, pictures, sheet):
    """Camera and compression, with the noise of the paper itself: texture in a picture is no noise."""
    jpeg, every = camera.find_jpeg(crop), camera.find_noise(crop)
    inside = np.zeros(crop.shape[:2], np.uint8)
    for p in pictures:
        cv2.fillPoly(inside, [np.round(p).astype(np.int32)], 1)
    inside = cv2.dilate(inside, np.ones((13, 13), np.uint8))
    # Noise can not be seen on paper that is burnt out, or when hardly any paper is left.
    if not sheet.known or sheet.level.max() > 247 or (inside == 0).sum() < 40 * camera.TILE ** 2:
        return camera.Camera(every, jpeg)
    own = camera.find_noise(crop, inside)
    if own is None or every is None:
        return camera.Camera(own, jpeg)
    knots = np.unique(np.concatenate([own.level, every.level]))
    most = 1.25 * float(np.interp(sheet.level @ LUMA, own.level, own.strength))
    seen = np.interp(knots, every.level, every.strength)
    beside = (knots >= own.level[0]) & (knots <= own.level[-1])
    seen = np.where(beside, np.interp(knots, own.level, own.strength), np.minimum(seen, most))
    return camera.Camera(dataclasses.replace(own, level=knots, strength=np.maximum(seen, .3)), jpeg)


def _finest(image, keep=None, tile=8):
    """Brightness and finest variation of small calm places: what a texture seldom reaches."""
    grey = image.astype(np.float32) @ LUMA
    fine, slow = grey - _blur(grey, 1), _blur(grey, 2.5)
    h, w = (v // tile * tile for v in grey.shape)
    cut = lambda a: a[:h, :w].reshape(h // tile, tile, w // tile, tile).swapaxes(1, 2).reshape(-1, tile * tile)
    calm = np.ptp(cut(slow), 1) < 14
    if keep is not None:
        calm &= cut(keep).all(1)
    fine, light = cut(fine)[calm], cut(slow)[calm].mean(1)
    spread = fine.std(1)
    plain = np.abs(fine).max(1) < 3.8 * np.maximum(spread, .05)
    return light[plain], spread[plain]


def _worn(image, quad):
    """(brightness, finest grain) in the old picture. Shadows on film are rougher than paper."""
    x0, y0, x1, y1 = _grow(bounds(quad), 0, image.shape)
    if min(x1 - x0, y1 - y0) < 24:
        return None
    inside = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(inside, [np.round(quad - (x0, y0)).astype(np.int32)], 1)
    light, spread = _finest(image[y0:y1, x0:x1], cv2.erode(inside, np.ones((9, 9), np.uint8), borderValue=0) > 0)
    found = []
    for low in range(0, 256, 24):
        own = spread[(light >= low) & (light < low + 24)]
        if len(own) < 12:
            continue
        a, b, c = np.percentile(own, (15, 30, 60))
        if c < 1.6 * a + .1:                   # Noise is the same everywhere, texture is not
            found.append((float(light[(light >= low) & (light < low + 24)].mean()), float(b)))
    return tuple(np.array(v) for v in zip(*found)) if found else None


def _tuned(raw, jpeg, fine):
    """The noise, made as strong at each brightness as it is in the picture that was here."""
    level = np.linspace(8, 248, 11)
    strength, change = np.interp(level, raw.level, raw.strength), np.ones(11)
    steps = np.repeat(np.repeat(level, 48)[:, None], 160, 1)[..., None].astype(np.float32) * np.ones(3, np.float32)
    for turn in range(6):
        now = dataclasses.replace(raw, level=level, strength=strength * change)
        out = steps + now.on(steps, turn)
        out = np.round(jpeg.apply(out, 0, 0) if jpeg else np.clip(out, 0, 255))
        have = np.array([np.percentile(_finest(out[i*48:i*48+48])[1], 30) for i in range(11)])
        step = np.log(np.maximum(fine[1], .1) / np.maximum(np.interp(fine[0], level, have), .1))
        change = np.clip(change * np.exp(.7 * np.interp(level, fine[0], step)), .7, 2.6)
    return dataclasses.replace(raw, level=level, strength=strength * change)


def study(image, quad, spot=None, old=True, holes=None):
    """Measure the page around a picture. `spot` is what `place.outline` found; `old` tells
    whether a printed picture is there now."""
    q = np.asarray(spot["inner"] or spot["quad"] if spot else quad, float)
    x0, y0, x1, y1 = box = _grow(bounds(quad), 300, image.shape)
    if max(x1 - x0, y1 - y0) > 2200:           # Enough to know the grain; keep one corner of the picture
        x1, y1 = min(x1, x0 + 2200), min(y1, y0 + 2200)
    crop = image[y0:y1, x0:x1]
    sheet = paper(image, spot["quad"] if spot else quad, holes)
    cam = _camera(crop, [np.asarray(p, float) - (x0, y0) for p in ([quad] if old else holes or [])], sheet)
    soft = spot["soft"] if spot else softness(crop)
    # A photo in a screenshot has grain of its own; the page beside it has none.
    beside = _flat(crop, np.asarray(quad, float) - (x0, y0))
    digital = cam.jpeg is None and (beside > .85 or beside > .5 and cam.noise is None)
    # Strong compression can flatten a scan too, but only a drawn page keeps sharp edges as well.
    drawn = beside > .5 and (soft is None or soft < .6)
    clean = digital or cam.noise is None and (drawn or soft is None or soft < SHARP)
    pressed = clean and not digital and cam.jpeg is not None  # Exact, but for the compression
    soft = .7 if soft is None else soft
    small = cv2.resize(image, None, fx=(k := min(1., 700 / max(image.shape[:2]))), fy=k,
                       interpolation=cv2.INTER_AREA).astype(np.float32)
    neutral = bool((image[..., 0] == image[..., 1]).all() and (image[..., 1] == image[..., 2]).all())
    white, black, grey, cast = _inks(image, crop, box[:2], small, q, sheet, old, cam)
    if clean:
        white, black, grey, cast = np.full(3, 255.), np.zeros(3), 0., 1.
    if pressed:
        clean, soft = False, .15
    elif neutral and not clean:
        grey, white, black = 1., np.full(3, white @ LUMA), np.full(3, black @ LUMA)
    dots = find_dots(image, q, float(soft), (black, white),
                     float(cam.noise.strength.mean()) if cam.noise is not None else 0.) if old and not clean and not pressed else None
    if dots:                                   # The dots themselves show the ink
        x0, y0, x1, y1 = _grow(bounds(q), -4, image.shape)
        seen = image[y0:y1:2, x0:x1:2].reshape(-1, 3).astype(np.float32)
        ink = np.percentile(seen, 2, axis=0) + (cam.noise.strength.mean() if cam.noise else 0)
        if ink @ LUMA < black @ LUMA:
            black = np.full(3, ink @ LUMA) if neutral else ink
        if dots.span:
            dots.amount = float(np.clip(dots.amount * dots.span / max((white - black) @ LUMA, 8), .1, 1.6))
    reach = _reach(image, q, sheet, white, black, dots, cam) if old and not clean and not pressed and grey > .5 else None
    return Look(clean, sheet, np.float32(white), np.float32(black), grey, neutral, float(soft), cam,
                (box[0], box[1]), dots, reach, cast,
                _worn(image, q) if old and not clean and not dots and cam.noise is not None else None)


def _odd(rgb, tint):
    """Colour that is not the paper's own tint, for telling grey print from coloured."""
    c = rgb / np.maximum(tint, 1e-3)
    return c.max(-1) - c.min(-1)


def _stock(image, sheet, level, grain):
    """White as printed on this page: the paper, unless that is itself a printed tint."""
    x0, y0, x1, y1 = sheet.box
    h, w = sheet.small.shape[:2]
    small = cv2.resize(image[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    rel = small / np.maximum(sheet.small, 1)
    light = rel @ LUMA
    near = np.abs(light - 1)[np.abs(light - 1) < .12]
    uneven = min(1.48 * float(np.median(near)), .025) if len(near) else 0.  # Clouds in old paper are no white boxes
    over = light > 1 + max(.035 + .5 * grain / max(level @ LUMA, 1), 3.5 * uneven)
    if over.mean() > .003:                     # White rims or boxes on the page
        share = np.percentile(rel[over], 96, axis=0)
        return np.minimum(level * share, 255)
    strong = (level.max() - level.min()) / max(level.max(), 1)
    pull = np.clip((strong - .14) / .12, 0, 1)  # No paper has a strong colour
    return level + (level.max() * np.float32([1, .985, .95]) - level) * pull


def _reach(image, quad, sheet, white, black, dots, cam):
    """The darkest and lightest tone a fine screen printed, as shares from ink to paper, or None.

    Fine dots never close or vanish entirely, so a picture has neither solid ink nor bare paper.
    """
    period = 1 / np.hypot(*next(w for w in dots.waves if w)[0]) if dots else 0
    fine = float(np.clip((5 - period) / 1.4, 0, 1))
    if dots and dots.contrast or not fine:
        return None
    box = x0, y0, x1, y1 = _grow(bounds(quad), 0, image.shape)
    inside = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(inside, [np.round(quad - (x0, y0)).astype(np.int32)], 1)
    inside = cv2.erode(inside, np.ones((13, 13), np.uint8), borderValue=0) > 0
    if inside.sum() < 400:
        return None
    grey = image[y0:y1, x0:x1].astype(np.float32) @ LUMA
    if not dots:                               # Too fine to see one by one, but rougher than the paper
        rough = float(np.median(np.abs(grey - _blur(grey, 1.2))[inside])) * 1.48
        usual = float(cam.noise.strength.max()) if cam.noise is not None else .5
        if rough < 1.3 * usual + .5:
            return None
    calm = _blur(grey, 2.2) / (sheet.light(box) @ LUMA)
    ink, bare = black @ LUMA, white @ LUMA
    low, high = np.clip((np.percentile(calm[inside], (.3, 99.8)) - ink) / max(bare - ink, 1), 0, 1)
    sure = np.clip((high - low - .25) / .25, 0, 1)  # A dull picture may not use all tones
    # Only a sizable dark area tells how dark the screen gets. Else expect nearly the ink itself.
    deep = np.clip(((calm[inside] - ink) / max(bare - ink, 1) < low + .06).mean() / .04 - .25, 0, 1)
    if dots:                                   # A dull picture's darkest tone is lighter than the screen's
        low = min(low, float(np.interp(period, (2.5, 3.4, 4.5), (.3, .09, .05))))
    low = fine * (sure * deep * low + (1 - sure * deep) * min(low, .05))
    high = 1 - fine * (1 - (sure * high + (1 - sure) * max(high, .92)))
    return (float(low), float(high)) if low > .02 or high < .98 else None


def _cast(seen, white, tint):
    """How much of the paper's tint the light greys of a picture show: 0 to 1."""
    way = np.log(np.maximum(tint, .05))
    if np.abs(way).max() < .015:
        return 1.
    light = seen @ LUMA
    use = seen[(light > .55 * (white @ LUMA)) & (light < .985 * (white @ LUMA))]
    if len(use) >= 30:
        colour = np.log(np.maximum(use, 1) / (use @ LUMA)[:, None])
        along = colour @ way / (way @ way)
        off = np.abs(colour - along[:, None] * way).max(1)
        grey = along[(off < .04) & (along > -.7) & (along < 1.4)]
        if len(grey) > .04 * len(seen):
            return float(np.clip(np.percentile(grey, 35), 0, 1))
    return .5                                  # Nothing to learn from: change less


def _dim(image, sheet, q):
    """Whether this is light paper in poor light: what is printed around the picture is darker than it."""
    if not sheet.known or sheet.level @ LUMA < 35:
        return False
    x0, y0, x1, y1 = sheet.box
    h, w = sheet.small.shape[:2]
    small = cv2.resize(image[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    rel = (small @ LUMA) / np.maximum(sheet.small @ LUMA, 1)
    around = np.ones((h, w), np.uint8)
    cv2.fillPoly(around, [np.round((q - (x0, y0)) * (w / (x1 - x0), h / (y1 - y0)) - .5).astype(np.int32)], 0)
    around = cv2.erode(around, np.ones((5, 5), np.uint8), borderValue=1) > 0
    if around.sum() < 200:
        return False
    dark, bright = np.percentile(rel[around], (.7, 99.3))
    return bool(1 - dark > max(.12, 2.5 * (bright - 1)))


def _inks(image, crop, corner, small, q, sheet, old, cam):
    """White, black and how grey the print is."""
    grain = float(cam.noise.strength.max()) if cam.noise is not None else 0.
    level = np.float32(sheet.level)
    calm = float(np.interp(level @ LUMA, cam.noise.level, cam.noise.strength)) if grain else 0.
    bright = _blur(small, .8)
    top = float(np.percentile(bright @ LUMA, 99))
    pale = level @ LUMA > max(95, .72 * top)   # Print on light paper, not on a dark page
    dim = not pale and _dim(image, sheet, q)
    pale |= dim
    every = crop[::2, ::2].reshape(-1, 3).astype(np.float32)
    light = every @ LUMA
    whites = np.median(every[light >= np.percentile(light, 99.6)], 0) - .8 * grain
    if not pale and np.ptp(whites) > .1 * whites.max():  # A yellow moon is not what white looks like
        whites = whites @ LUMA + (whites - whites @ LUMA) * .1 * whites.max() / np.ptp(whites)
    white = level if pale else whites
    if pale and not dim:                       # A strong colour in poor light is the light's
        white = _stock(image, sheet, level, calm)
    # The darkest marks on the page are ink. The old picture's own colours say nothing about it.
    away = np.ones(crop.shape[:2], np.uint8)
    if old:
        cv2.fillPoly(away, [np.round(q - corner).astype(np.int32)], 0)
        away = cv2.erode(away, np.ones((9, 9), np.uint8))
    dark = crop[away > 0][::2].astype(np.float32)
    dark = dark if len(dark) > 2000 else crop.reshape(-1, 3).astype(np.float32)
    shade = dark @ LUMA
    lows = dark[shade <= np.percentile(shade, .4)]
    black = np.median(lows, 0) + .8 * grain
    # Thin strokes never reach full black. Without a solid area, expect the ink to be darker.
    solid = cv2.dilate(crop[::1] @ LUMA, np.ones((3, 3), np.uint8))[away > 0]
    thin = np.clip((np.percentile(solid, .4) - black @ LUMA) / 40, 0, 1) if len(solid) else 1.
    black = black * (1 - thin * np.clip(1 - .12 * (white @ LUMA) / max(black @ LUMA, 1), 0, .7))
    tint = np.clip(white / max(white @ LUMA, 1), .8, 1.25)
    black = .35 * black + .65 * tint * (black @ LUMA)
    if not pale and black @ LUMA > .8 * (level @ LUMA):
        black = level * .75
    contrast = (level if pale else whites) @ LUMA - black @ LUMA
    if contrast < 70:                          # Hardly any print to learn from
        black = np.minimum(black, white * .16)
    tint = np.clip(white / max(white @ LUMA, 1), .6, 1.5)
    page = float(np.percentile(_odd(_blur(small, 1.2), tint), 99.5))
    alone = 1 - np.clip((page - 11) / 10, 0, 1)
    cast, lighter = .5 if pale else 1., 0.
    if old:
        x0, y0, x1, y1 = box = _grow(bounds(q), 0, image.shape)
        k = min(1., 500 / max(x1 - x0, y1 - y0, 1))
        light = sheet.light(box)
        size = max(2, round((x1 - x0) * k)), max(2, round((y1 - y0) * k))
        print_ = cv2.resize(image[y0:y1, x0:x1].astype(np.float32) / light, size, interpolation=cv2.INTER_AREA)
        print_ = _blur(print_, 1.1 if k > .6 else .6)
        mask = np.zeros(print_.shape[:2], np.uint8)
        p = (q - (x0, y0)) * (size[0] / (x1 - x0), size[1] / (y1 - y0))
        cv2.fillPoly(mask, [np.round(p - .5).astype(np.int32)], 1)
        inner = cv2.erode(mask, np.ones((5, 5), np.uint8), borderValue=0) > 0
        seen = print_[inner if inner.sum() > 60 else mask > 0]
        if len(seen) > 30:
            high, low = np.percentile(seen, 99.6, axis=0), np.percentile(seen @ LUMA, .4)
            if high @ LUMA > white @ LUMA + max(5, 1.5 * grain):
                # Whiter than the paper, so it is no ink on this paper: only the light counts.
                white = np.full(3, np.clip(max(high.max(), white @ LUMA), 0, 255), np.float32)
                black = np.minimum(black, low) * .6
            else:
                ink, k = black @ LUMA, 0.
                least = np.percentile(seen, .4, axis=0).min()
                if pale and not dim and np.ptp(seen, axis=1).max() > 1 and \
                        (high - white).max() > 3 + .5 * calm:
                    # Bluer than ink on this cream paper can be: laid on it, with a white and black of its own
                    own = float(high.max())
                    k = float(np.clip((own / (white @ LUMA) - .94) / .05, 0, 1))
                    top = float(np.percentile(bright.max(-1), 99.5))
                    lighter = max(own, white @ LUMA)
                    lighter += .5 * k * max(0., top - lighter)
                share = min(low / max(ink, 1), least / max(black.min(), 1))
                if share < 1 or k:             # No colour of a print is darker than its black
                    black = black * np.clip(share, .04, 1) * (1 - .4 * k)
                elif low < ink + 45:
                    # Newsprint is lighter than its words. A colour picture may just have had no black.
                    black = black + (low - ink) * (.25 if np.ptp(seen, axis=1).max() < 1 else .08)
            if dim:
                cast = 1.
            elif pale:
                cast = _cast(seen, white, white / max(white @ LUMA, 1))
            if lighter > white @ LUMA:
                white, cast = np.full(3, min(lighter, 255), np.float32), 1.
            tones = np.percentile(_odd(seen, tint), 98)
            busy = np.ptp(np.percentile(seen @ LUMA, (5, 95))) > 40
            if busy:                           # A flat old picture tells nothing about the inks
                alone = max(alone, 1 - np.clip((tones - 13) / 10, 0, 1))
            if alone > .5 and busy and np.ptp(seen, axis=1).max() > 1:
                # One ink: its own colour follows from the picture's dark and light tones
                shade = seen @ LUMA
                bend = np.stack([np.polyfit(shade, seen[:, c], 1) for c in range(3)], 1)
                hue = np.clip(bend[0] * (black @ LUMA) + bend[1], .7 * (black @ LUMA), 1.4 * (black @ LUMA))
                black = hue * (black @ LUMA) / max(hue @ LUMA, 1)
    return np.float32(white), np.float32(np.minimum(black, white * .6)), float(alone), cast


# Drawing ----------------------------------------------------------------------------------

def _within(art, crop, w, h, flip_h, flip_v):
    """The shown part of a picture at w x h pixels: premultiplied colour and coverage."""
    W, H = art.size
    x0, y0, x1, y1 = crop
    a, b, c, d = max(x0, 0), max(y0, 0), min(x1, 1), min(y1, 1)
    left, right = (round((v - x0) / (x1 - x0) * w) for v in (a, c))
    top, bottom = (round((v - y0) / (y1 - y0) * h) for v in (b, d))
    right, bottom = max(right, left + 1), max(bottom, top + 1)
    size = right - left, bottom - top
    part = (a * W, b * H, c * W, d * H)
    full = (left, top, right, bottom) == (0, 0, w, h)
    if art.mode == "RGBA":
        art = art.convert("RGBa")
    how = Image.LANCZOS
    got = np.asarray(art.resize(size, how, box=part, reducing_gap=3.0), np.float32)
    rgb, alpha = got[..., :3], got[..., 3] / 255 if got.shape[2] == 4 else None
    if not full:
        alpha = np.ones(size[::-1], np.float32) if alpha is None else alpha
        pad = (top, h - bottom), (left, w - right)
        rgb, alpha = np.pad(rgb, (*pad, (0, 0))), np.pad(alpha, pad)
    if flip_h:
        rgb, alpha = rgb[:, ::-1], None if alpha is None else alpha[:, ::-1]
    if flip_v:
        rgb, alpha = rgb[::-1], None if alpha is None else alpha[::-1]
    return np.ascontiguousarray(rgb), None if alpha is None else np.ascontiguousarray(alpha)


def _warp(image, quad, box, border=cv2.BORDER_REPLICATE):
    """Draw an image into a quad of the page."""
    h, w = image.shape[:2]
    q = np.asarray(quad, np.float64)
    x0, y0, x1, y1 = box
    whole = np.round(q - (x0, y0), 2)
    if (w, h) == tuple(np.round(whole[2] - whole[0]).astype(int)) and \
            np.abs(whole - np.round(whole)).max() < .06 and \
            np.abs(whole - [whole[0], [whole[2, 0], whole[0, 1]], whole[2], [whole[0, 0], whole[2, 1]]]).max() < .06:
        left, top = np.round(whole[0]).astype(int)  # Exact pixels stay exact
        pad = lambda a, n: (max(0, a), max(0, n - a))
        px, py = pad(left, x1 - x0 - w), pad(top, y1 - y0 - h)
        big = cv2.copyMakeBorder(image, *py, *px, border)
        a, b = max(0, -top), max(0, -left)
        return big[a:a + y1 - y0, b:b + x1 - x0].copy()
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - .5,
                                    np.float32(q - (x0, y0) - .5))
    return cv2.warpPerspective(image, m, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC, borderMode=border)


def _matched(crop, quad, shape):
    """Trim a crop so that the picture keeps its proportions in a slightly different shape."""
    (a, b), (c, d) = sides(quad), sides(shape)
    x0, y0, x1, y1 = crop
    if min(crop) < -1e-6 or max(crop) > 1 + 1e-6:
        return crop
    ratio = (c / d) / (a / b)
    if ratio > 1:
        spare = (y1 - y0) * (1 - 1 / ratio) / 2
        return [x0, y0 + spare, x1, y1 - spare]
    spare = (x1 - x0) * (1 - ratio) / 2
    return [x0 + spare, y0, x1 - spare, y1]


def printed(look, art, edit, shape, box, radius=0., oval=False):
    """The picture as the page would show it, without grain: (colour, coverage) over `box`."""
    w, h = (max(1, round(v)) for v in sides(shape))
    crop = edit["crop"] if edit.get("fit") == "stretch" else _matched(edit["crop"], edit["quad"], shape)
    rgb, alpha = _within(art, crop, w, h, edit["flip_h"], edit["flip_v"])
    # Pictures with too few pixels are soft already.
    scale = max((crop[2] - crop[0]) * art.width / w, 1e-3)
    own = .3 if scale >= 1 else .42 / scale
    extra = 0. if look.clean else float(np.sqrt(max(0., look.soft ** 2 - own ** 2)))
    colour = _warp(rgb, shape, box)
    cover = None if alpha is None else np.clip(_warp(alpha, shape, box), 0, 1)
    if cover is not None:
        solid = colour / np.maximum(cover, 1e-3)[..., None]
        known = cover > .5                     # Colour continues past the shape, so no rim appears
        if known.any():
            near = _spread_fast(solid, known)
            colour = np.where(known[..., None], solid, near)
        cover = _blur(cover, extra)
    light = 1. if look.clean else look.paper.light(box)
    if look.dots:
        level = np.clip(np.float32(colour) / 255, 0, 1)
        if look.grey > .5:
            level = np.repeat((level @ LUMA)[..., None], 3, 2)
        # Ink and paper mix as the scanner stores them.
        if look.reach:
            level = look.reach[0] + (look.reach[1] - look.reach[0]) * level
        level = look.dots.screen(level, box)
        colour = (look.black + (look.white - look.black) * np.clip(level, -.05, 1.1)) * light
        colour = colour.astype(np.float32)
    else:
        colour = _blur(look.tone(np.clip(colour, 0, 255), light), extra)
    d = depth(shape, radius, oval, box)
    if look.clean:
        mask = np.clip(d + .5, 0, 1)
        mask[np.abs(mask - np.round(mask)) < .02] = np.round(mask[np.abs(mask - np.round(mask)) < .02])
    else:
        mask = rise(d, look.dots.soft if look.dots else look.soft)
        if look.dots:                          # A copier sharpens the border as well
            mask = look.dots.curve(mask).astype(np.float32)
    return colour, mask, cover, d


def _spread_fast(values, known):
    """Colour of the nearest known pixels, smoothly."""
    out, left = values.copy(), ~known
    weight = known.astype(np.float32)
    for sigma in (2, 6, 18):
        seen = cv2.GaussianBlur(weight, (0, 0), sigma)
        fresh = left & (seen > .02)
        if fresh.any():
            colour = cv2.GaussianBlur(values * weight[..., None], (0, 0), sigma)
            out[fresh] = colour[fresh] / seen[fresh][:, None]
            left = left & ~fresh
    return out


def _stains(page, d, square, reach, noise, wide=6):
    """What is left of the old picture just outside its measured edge, where that is not quite straight.

    Marks that go on further out, such as shadows, rules and words, belong to the page. `square` is
    the distance without rounded corners: a bent corner may only seem round.
    """
    near, ring = (d <= -reach) & (square > -reach - wide), (square <= -reach - wide) & (square > -reach - wide - 2)
    if not near.any() or not ring.any():
        return np.zeros(d.shape, bool)
    least = 9 + 3 * (float(noise.strength.max()) if noise is not None else 0.)
    far = _spread_fast(page, square <= -reach - wide - 6)
    calm = _blur(page, .6)
    other = (ring & (np.abs(calm - far).max(2) > least)).astype(np.uint8)
    other = cv2.dilate(other, np.ones((2 * wide + 5,) * 2, np.uint8)) > 0
    around = _spread_fast(page, square <= -reach - wide)
    away = np.abs(calm - around).max(2)
    # It starts at the picture and fades outwards; a rule close by is darker further out.
    level = np.where(d > -reach, away, 0).astype(np.float32)
    for _ in range(int(1.5 * wide) + 2):
        level = np.where(near & (away < 1.1 * (more := cv2.dilate(level, np.ones((3, 3), np.uint8))) + 3),
                         np.minimum(away, more), level)
    rule = (near & (away > least) & (level == 0)).astype(np.uint8)
    other |= cv2.dilate(rule, np.ones((5, 5), np.uint8)) > 0
    marks = near & ~other & (away > least)
    return (cv2.dilate(marks.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & near & ~other


def _halo(page, behind, d, soft, reach, wide=4):
    """Overshoot that sharpening left along the old edge: its share of the step, by distance outside.

    None if there is none. Learnt from the band the old picture did not blur into.
    """
    old = _spread_fast(page, d > reach + 1)
    step = (behind - old) @ LUMA
    rest = (page - behind) @ LUMA
    use = (np.abs(step) > 40) & (d < -.5) & (d > -reach - wide)
    at, shares = np.arange(1, int(reach + wide) + 1), []
    for v in at:                               # What is left of the blurred edge itself is no overshoot
        m = use & (np.abs(d + v) < .5)
        if m.sum() < 60:
            return None
        left = 1 - rise(np.float32([v]), soft)[0]
        shares.append(np.median(rest[m] / step[m]) + left)
    shares = np.clip(shares, 0, .3)
    if shares.max() < .015 or shares[-1] > .5 * shares.max():
        return None                            # A shadow or a tinted margin does not end so soon
    return at, shares


def _thin(page, light, least, size=11):
    """Rules and words on the page: marks too thin to be paper."""
    grey, kernel = _blur(page @ LUMA, .5), np.ones((size, size), np.uint8)
    away = cv2.morphologyEx(grey, cv2.MORPH_CLOSE if light else cv2.MORPH_OPEN, kernel) - grey
    return cv2.dilate((np.abs(away) > least).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def replace(image, look, art, edit, spot):
    """New pixels for a picture that is swapped where it is: (RGBA, page box).

    Rims, keylines and shadows around the old picture stay; only its own area and the few pixels
    it bled into are drawn again.
    """
    rim = spot["inner"] is not None
    shape = np.asarray(spot["inner"] if rim else spot["quad"], float)
    soft = max(look.soft, .3)
    reach = .6 if look.clean else 3 * soft + .7
    x0, y0, x1, y1 = box = _grow(bounds(shape), np.ceil(reach) + 18, image.shape)
    colour, mask, _, d = printed(look, art, edit, shape, box, spot["inside"] if rim else spot["radius"],
                                 spot["oval"])
    page = image[y0:y1, x0:x1].astype(np.float32)
    touched = d > -reach
    edge = touched & (d < reach + 1)
    if look.clean:
        solid = mask >= 1
        out = np.where(solid[..., None], colour, page)
        part = (mask > 0) & ~solid
        if part.any():
            around = _spread_fast(page, d < -.6)
            out[part] = (around * (1 - mask[..., None]) + colour * mask[..., None])[part]
        touched = mask > 0
    else:
        grain = np.ones(mask.shape, np.float32)
        if rim:                                # Too narrow to see clean: take the old picture out of it
            old = _spread_fast(page, d > reach)
            share = np.where(mask < .5, 1 - mask, 0)
            bare = np.clip((page - old * mask[..., None]) / np.maximum(1 - mask, .5)[..., None], 0, 255)
            weight = share ** 2
            seen = cv2.GaussianBlur(weight, (0, 0), 1.2)
            behind = cv2.GaussianBlur(bare * weight[..., None], (0, 0), 1.2) / np.maximum(seen, 1e-4)[..., None]
            behind = np.where((mask < .5)[..., None], bare, behind)
            grain = np.where(mask < .5, mask, 1).astype(np.float32)
        else:
            square = depth(shape, 0, False, box) if spot["radius"] and not spot["oval"] else d
            stain = _stains(page, d, square, reach, look.camera.noise)
            touched |= stain
            known = (d <= -reach) & ~stain
            noise = float(look.camera.noise.strength.max()) if look.camera.noise is not None else 0.
            known &= ~_thin(page, float(look.paper.level @ LUMA) > 110, 9 + 3 * noise) | (d < -reach - 12)
            far = known & (d < -reach - 4)     # Beyond any overshoot
            halo = _halo(page, _spread_fast(page, far), d, soft, reach) if not look.dots and far.any() else None
            if halo:
                known, edge = far, edge | (d > -reach - 4) & (d <= -reach) & known
                touched |= edge
            behind = np.where((edge | stain)[..., None], _spread_fast(page, known), page)
        m = mask[..., None]
        clean = np.where(touched[..., None], behind * (1 - m) + colour * m, page)
        if not rim and halo:                   # The new edge was sharpened like the old one
            step = behind - _blur(_spread_fast(colour, d > 1), 1.5)
            share = np.interp(np.abs(d), (0, *halo[0], halo[0][-1] + 1), (0, *halo[1], 0)).astype(np.float32)
            clean += np.where(touched, share * np.sign(-d), 0)[..., None] * step
        out = look.develop(clean, box, np.where(touched, grain, 0).astype(np.float32))
    alpha = np.where(touched, 255, 0).astype(np.uint8)
    out = np.where(touched[..., None], np.clip(np.round(out), 0, 255), page).astype(np.uint8)
    return np.dstack([out, alpha]), box


def place(shape_of, look, art, edit, spot, size):
    """New pixels for a picture put on top of the page: (RGBA, page box)."""
    shape = np.asarray(shape_of, float)
    soft = max(look.soft, .3)
    box = _grow(bounds(shape), 1 if look.clean else 3 * soft + 1, size)
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    k = 1. if spot is None else np.sqrt(abs(cv2.contourArea(np.float32(shape))) /
                                        max(1, cv2.contourArea(np.float32(spot["inner"] or spot["quad"]))))
    radius = 0. if spot is None else k * (spot["inside"] if spot["inner"] else spot["radius"])
    colour, mask, cover, _ = printed(look, art, edit, shape, box, radius, bool(spot and spot["oval"]))
    out = look.develop(colour, box)
    if cover is not None:
        mask = mask * cover
    alpha = np.clip(np.round(mask * edit["opacity"] * 255), 0, 255).astype(np.uint8)
    return np.dstack([np.clip(np.round(out), 0, 255).astype(np.uint8), alpha]), box


def carry(image, base, edit, spot, before, now, frame=False):
    """A printed picture at another place or size: (RGBA, page box) or None.

    Its own pixels already have the look of the page. Only the light changes, from the paper
    `before` to the paper `now`, and old paper does not come along at the edges. `frame` takes the
    printed frame alone, continued inwards.
    """
    quad, (a, b, c, d) = np.asarray(edit["quad"], float), edit["crop"]
    u = (a, c) if not edit["flip_h"] else (c, a)
    v = (b, d) if not edit["flip_v"] else (d, b)
    corners = np.array([[u[0], v[0]], [u[1], v[0]], [u[1], v[1]], [u[0], v[1]]])
    from_ = np.c_[corners, np.ones(4)] @ affine(base)[:, :2]      # Page spots that end up in the corners
    m = np.linalg.lstsq(np.c_[from_, np.ones(4)], quad, rcond=None)[0].T
    still = np.abs(m[:, :2] - np.eye(2)).max() < 1e-3
    if still:                                  # A plain move keeps every pixel
        m = np.float64([[1, 0, np.round(m[0, 2])], [0, 1, np.round(m[1, 2])]])
    k = float(np.sqrt(abs(np.linalg.det(m[:, :2]))))
    move = lambda p: np.asarray(p, float) @ m[:, :2].T + m[:, 2]
    whole = min(edit["crop"]) > -1e-4 and max(edit["crop"]) < 1 + 1e-4
    trimmed = a > 1e-3 or b > 1e-3 or c < 1 - 1e-3 or d < 1 - 1e-3
    soft = max(spot["soft"], .3) if spot else 1.
    shape = move(spot["quad"]) if spot else move(np.asarray(base, float))
    size = 3 * soft * max(k, 1) + 2
    x0, y0, x1, y1 = box = _grow(bounds(shape), size, image.shape)
    if x1 <= x0 or y1 <= y0:
        return None
    A, B, C, D = part = _grow(bounds(spot["quad"] if spot else base), 12, image.shape)
    page = image[B:D, A:C].astype(np.float32)
    ratio = np.ones(3, np.float32)
    if before.known and now.known:
        change = now.level / np.maximum(before.level, 1)
        grey = float(change @ LUMA)
        if .5 < grey < 2 and min(before.level.mean(), now.level.mean()) > 95:
            ratio = change
        page = page / np.maximum(before.light(part), .05)
    if k < .98:
        page = _blur(page, .45 * float(np.sqrt(1 / k ** 2 - 1)))
    shift = m.copy()
    # Pixel centres sit half a pixel in.
    shift[:, 2] += m[:, :2] @ (np.array([A, B]) + .5) - (x0, y0) - .5
    draw = lambda p, border=cv2.BORDER_REPLICATE: cv2.warpAffine(
        p, shift, (x1 - x0, y1 - y0), flags=cv2.INTER_NEAREST if still else cv2.INTER_CUBIC, borderMode=border)
    if spot:                                   # Take the old paper out of the edge
        d_ = depth(np.asarray(spot["quad"], float), spot["radius"], spot["oval"], part)
        near = d_ > (min(1.5 * soft, spot["depth"] / 2 - .3) if frame else 1.5 * soft)
        if frame:
            inner = depth(np.asarray(spot["inner"], float), spot["inside"], spot["oval"], part)
            near &= inner < -min(1.2 * soft, spot["depth"] / 2 - .3)
        if near.any():
            page = np.where(near[..., None], page, _spread_fast(page, near))
    colour = draw(page)
    if before.known and now.known:
        colour = colour * now.light(box) * ratio
    if spot:
        mask = rise(depth(shape, spot["radius"] * k, spot["oval"], box), soft * min(1., max(k, .6)))
    else:                                      # An irregular shape brings some paper: fade that out
        mask = np.clip(depth(shape, 0, False, box) / max(2, min(8, .06 * min(sides(shape)))) + .2, 0, 1)
    if trimmed or not whole:
        mask = np.minimum(mask, rise(depth(quad, 0, False, box), soft))
    alpha = np.clip(np.round(mask * edit["opacity"] * 255), 0, 255).astype(np.uint8)
    return np.dstack([np.clip(np.round(colour), 0, 255).astype(np.uint8), alpha]), box


def cover(image, quad, spot=None):
    """Paper to hide a printed picture: (RGBA, page box), or None when there is no paper to see."""
    q = np.asarray(quad, float)
    margin = max(3, round(.012 * max(np.ptp(q[:, 0]), np.ptp(q[:, 1]))))
    shapes = [q] if spot is None else [q, np.asarray(spot["quad"], float)]
    sheet = paper(image, shapes[-1], shapes)
    around = bounds(np.concatenate(shapes))
    x0, y0, x1, y1 = box = _grow(around, margin + 6, image.shape)
    if not sheet.known or x1 <= x0 or y1 <= y0:
        return None
    a, b, c, d = _grow(around, 200, image.shape)
    avoid = np.zeros((d - b, c - a), np.uint8)
    for p in shapes:
        cv2.fillPoly(avoid, [np.round(p - (a, b)).astype(np.int32)], 1)
    crop = image[b:d, a:c]
    away = np.abs(crop.astype(np.float32) - sheet.at((a, b, c, d))).max(2)
    if avoid.all() or (away[avoid == 0] < 30).mean() < .3:
        return None
    avoid |= (away > 30).astype(np.uint8)
    cam = camera.study(crop, cv2.dilate(avoid, np.ones((5, 5), np.uint8)))
    out = cam.develop(sheet.at(box), x0 - a, y0 - b, 11)
    if (image[y0:y1, x0:x1, 0] == image[y0:y1, x0:x1, 2]).all():
        out = np.repeat((out @ LUMA)[..., None], 3, 2)
    alpha = np.clip((np.max([depth(p, 0, False, box) for p in shapes], 0) + margin) / 2, 0, 1)
    out = np.dstack([out, alpha * 255])
    return np.clip(np.round(out), 0, 255).astype(np.uint8), box


def over(top, under):
    """One rendition on another: (RGBA, page box) around both."""
    if top is None or under is None:
        return top or under
    boxes = np.array([top[1], under[1]])
    x0, y0, x1, y1 = box = (*boxes[:, :2].min(0).tolist(), *boxes[:, 2:].max(0).tolist())
    out = np.zeros((y1 - y0, x1 - x0, 4), np.float32)
    for pixels, (a, b, c, d) in (under, top):
        spot = out[b-y0:d-y0, a-x0:c-x0]
        alpha = pixels[..., 3:].astype(np.float32) / 255
        total = alpha + spot[..., 3:] * (1 - alpha)
        spot[..., :3] = (pixels[..., :3] * alpha + spot[..., :3] * spot[..., 3:] * (1 - alpha)) / np.maximum(total, 1e-6)
        spot[..., 3:] = total
    out[..., 3] *= 255
    return np.clip(np.round(out), 0, 255).astype(np.uint8), box


def mapped(points, base, quad):
    """Carry points measured in an old frame over to a new one."""
    p = np.asarray(points, float)
    m = np.linalg.inv(affine(base)) @ affine(quad)
    return p @ m[:2, :2] + m[2, :2]
