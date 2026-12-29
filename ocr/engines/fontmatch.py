"""Find the font family of a line, and the face (weight, italic) of each of its words.

A line is usually set in one family, but often in more than one weight: "**Breakfast:** served
from 7:00". So the family is decided for the whole line and the face for each word:

1. Sizes and spacings suggested by every face give a cheap loss per word and face, from the
   word's height, width and amount of ink. The best families go on.
2. Their words are drawn, blurred like the scan, and compared with it.
3. Similar lines on the page add their vote, because one short word can fit many fonts.

Losses are roughly squared errors in units of the usual measuring error, so about 1 to 4 per
word is a good match and more than 10 is a different font.
"""
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..catalog import CHAR_INDEX, catalog
from ..interfaces import Match
from ..shaping import clusters, gaps, measure, shaped

STRETCH_COST = 3.0                             # Loss per word of letters that are not as designed
EASED = 4.0                                    # Extra loss when sizes had to be ignored
SLANT = 6.0                                    # Loss of an upright face for slanted print
CHANGE = 9.0                                   # Loss that justifies another face inside a line
WORN = 7.0                                     # Usual loss above which print counts as damaged
MENDS = (.7, 1.3)                              # Smoothing for damaged print, at a line height of 26
FAMILIES = 14                                  # Families drawn, at least
FACES = 3                                      # Faces of each family drawn per word
DRAWN = 10                                     # Words drawn to choose the family
BLURS = (0, .6, 1.0, 1.5, 2.1)                 # Scan blur to try, in measurement pixels
RESIDUAL = .012                                # Usual squared difference of a correct drawing
STEP = 1.2                                     # Ratio between the sizes used for drawing
VOTE, VOTE_LIMIT, VOTE_GUARD = .5, 30, 2.5     # Influence of other lines
# What may differ from the font as designed: nothing, the letter spacing, or the width of the
# letters. Photographs need the last one, because a tilted sheet never flattens exactly.
FIXED, SPACED, STRETCHED = "fixed", "spaced", "stretched"


@dataclass
class Fit:
    """One family fitted to a line."""
    family: str
    loss: float                                # Per unit of evidence, without other lines
    total: float
    faces: list                                # Font of every word of the line
    size: float
    spacing: float
    baseline: float
    stretch: float = 1.0


@dataclass
class Reading:
    """All plausible families of one line, best first."""
    fits: list
    evidence: float                            # Grows with the number of letters
    blur: float


class SynthesisMatcher:
    name = "synthesis"

    def __init__(self):
        self._key = None

    def _group(self, fonts):
        """Rows of the metrics table for each family."""
        key = (id(catalog.metrics), tuple(f.id for f in fonts))
        if self._key != key:
            groups = {}
            for font in fonts:
                groups.setdefault(font.family, []).append(font)
            self._families = [(name, faces, np.array([catalog.row[f.id] for f in faces]))
                              for name, faces in groups.items()]
            self._key = key
        return self._families

    def read(self, line, fonts, also=()):
        """Fit families to a line. Families named in `also` are always included."""
        table = _Table(line)
        if not table.words:
            return None
        strict = self._read(line, table, fonts, also, 1.0)
        if strict and strict.fits[0].loss < 8.5:
            return strict
        # On a photographed page that did not flatten well, sizes and positions drift along the
        # line. Allow for that and rely on the shapes of the letters.
        loose = self._read(line, table, fonts, also, 4.0)
        best = loose if loose and (not strict or loose.fits[0].loss < strict.fits[0].loss) \
            else strict
        if best and best.fits[0].loss > 1.5 * WORN:
            return self._together(best, [self._smooth(line, s, fonts, also) for s in MENDS])
        return best

    def _smooth(self, line, sigma, fonts, also):
        """Read broken letters again with their gaps closed and their specks faded."""
        mended = replace(line, words=[_mend(w, line.scale, sigma * line.height / 26) for w in line.words])
        table = _Table(mended)
        return self._read(mended, table, fonts, also, 1.0) if table.words else None

    @staticmethod
    def _together(first, others):
        """One reading from several of the same line: a family should fit all of them."""
        readings = [first] + [r for r in others if r]
        names = {f.family for r in readings for f in r.fits}
        fits = []
        for name in sorted(names):
            own = [next((f for f in r.fits if f.family == name), None) for r in readings]
            loss = np.mean([f.loss if f else r.fits[-1].loss + 3 for f, r in zip(own, readings)])
            # Smoothing thickens strokes, so weight and size come from the page as it is.
            source = next(f for f in own if f)
            fits.append(replace(source, loss=float(loss), total=float(loss * first.evidence)))
        return Reading(sorted(fits, key=lambda f: f.total), first.evidence, first.blur)

    def _read(self, line, table, fonts, also, ease):
        families = self._group(fonts)
        fits = {}
        ranked = _suggest(table, families, ease)
        for loss, k, path, freedom in ranked[:180 if len(table.words) < 4 else 60] + \
                [r for r in ranked if families[r[1]][0] in also]:
            fit = _refine(table, families[k][2], path, freedom, ease)
            if fit and (k not in fits or fit.total < fits[k].total):
                fits[k] = fit
        drawn = sorted(range(len(table.words)), key=lambda i: -len(table.words[i].text))[:DRAWN]
        keep = int(np.clip(130 / (FACES * len(drawn)), FAMILIES, 36))
        order = sorted(fits, key=lambda k: fits[k].total)
        order = order[:keep] + [k for k in order[keep:] if families[k][0] in also]
        if not order:
            return None
        shapes = {k: _Shapes(line, table, fits[k], families[k][1], ease > 1) for k in order}
        for k in order:
            shapes[k].draw(drawn)
        # A light font looks bolder when blurred, so all families share one blur: that of the best.
        near = order[:8] if ease == 1 else order
        blur = min(BLURS, key=lambda b: min(shapes[k].losses(b).min(1).sum() for k in near))
        scored = []
        for k in order:
            total, _ = _path(shapes[k].losses(blur), table.weight)
            scored.append((total, k))
        scored.sort()
        out = []
        for total, k in scored:
            name, faces, _ = families[k]
            if len(drawn) < len(table.words) and (len(out) < 5 or name in also):
                shapes[k].draw(range(len(table.words)))
            _, path = _path(shapes[k].losses(blur), table.weight)
            fit = fits[k]
            extra = EASED if ease > 1 else 0.0
            out.append(Fit(name, total / table.weight.sum() + extra,
                           total + extra * table.weight.sum(),
                           table.spread([faces[j] for j in path]), fit.size, fit.spacing,
                           fit.baseline, fit.stretch))
        return Reading(out, float(table.weight.sum()), blur)

    def settle(self, reading, others):
        """Order the families of a reading, letting similar lines of the page vote."""
        size = {f.family: f.size for f in reading.fits}
        votes = dict.fromkeys(size, 0.0)
        count = 0
        for other in others:
            known = {f.family: f for f in other.fits}
            shared = next((f for f in other.fits if f.family in size), None)
            if shared is None or abs(shared.size / size[shared.family] - 1) > .05:
                continue                       # A heading may well use another font
            low = other.fits[0].total
            for name in votes:
                votes[name] += VOTE * min(VOTE_LIMIT, known[name].total - low
                                          if name in known else VOTE_LIMIT)
            count += 1
            if count == 4:
                break
        best = reading.fits[0].loss
        # Votes choose between plausible fonts. They never force one that does not fit.
        return sorted(reading.fits, key=lambda f: (
            f.loss - best > VOTE_GUARD, f.total + votes[f.family]))

    def rank(self, samples, fonts, top=5):
        """Rank families against lines printed in one style."""
        readings = [r for r in (self.read(line, fonts) for line in samples) if r]
        if not readings:
            return []
        fits = self.settle(readings[0], readings[1:])[:top]
        return [Match(main_face(f.faces, samples[0].words), score(f.loss), f.size, f.spacing,
                      f.stretch, f.baseline, f.faces) for f in fits]


def _mend(word, scale, sigma):
    """A word as it looks from further away, with the box of what remains."""
    pad = int(np.ceil(2 * sigma * scale))
    soft = cv2.GaussianBlur(cv2.copyMakeBorder(word.alpha.astype(np.float32), pad, pad, pad, pad,
                                               cv2.BORDER_CONSTANT), (0, 0), sigma * scale)
    ink = soft[soft > .3]
    if not ink.size:
        return word
    soft = np.minimum(soft / np.percentile(ink, 85), 1)
    solid = soft > .5
    rows, cols = np.flatnonzero(solid.any(1)), np.flatnonzero(solid.any(0))
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    return replace(word, alpha=soft[y0:y1, x0:x1], x0=word.x0 + (x0 - pad) / scale, x1=word.x0 + (x1 - pad) / scale,
                   top=word.top + (y0 - pad) / scale, bottom=word.top + (y1 - pad) / scale)


def score(loss):
    """Similarity from 0 to 1. A correct font usually scores above 0.7."""
    return float(np.exp(-loss / 12))


def main_face(faces, words):
    """The face that most letters use."""
    count = {}
    for face, word in zip(faces, words):
        count[face.id] = count.get(face.id, 0) + len(word.text)
    best = max(count, key=count.get)
    return next(f for f in faces if f.id == best)


def _capped(z, limit):
    """Squared error that stops growing, so that one bad measurement can not decide."""
    return limit * (1 - np.exp(-z / limit))


def _path(losses, weight=None):
    """Best face of each word when every change of face inside the line costs something.

    Where no face fits well, as in a worn photocopy, a change needs that much more evidence.
    """
    change = CHANGE
    if weight is not None and len(losses) > 1:
        change *= float(np.clip(np.median(losses.min(1) / weight) / WORN, 1, 6))
    cost, back = losses[0].copy(), []
    faces = np.arange(losses.shape[1])
    for row in losses[1:]:
        j = int(np.argmin(cost))
        stay = cost <= cost[j] + change
        back.append(np.where(stay, faces, j))
        cost = np.where(stay, cost, cost[j] + change) + row
    k = int(np.argmin(cost))
    path = [k]
    for step in reversed(back):
        path.append(int(step[path[-1]]))
    return float(cost[k]), path[::-1]


def _lean(word):
    """Above 0 if the strokes of a word slant like italics, below 0 if they stand upright."""
    alpha = word.alpha
    if len(word.text) < 2 or alpha.shape[0] < 8:
        return 0.0
    k = min(1.0, 32 / alpha.shape[0])
    small = cv2.resize(alpha, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else alpha
    h, pad = small.shape[0], int(small.shape[0] * .3)
    small = cv2.copyMakeBorder(small, 0, 0, pad, pad, cv2.BORDER_CONSTANT)

    def sharpness(degrees):
        """Straightened strokes make the ink of neighbouring columns differ most."""
        shear = np.tan(np.radians(degrees))
        turned = cv2.warpAffine(small, np.float32([[1, shear, -shear * h / 2], [0, 1, 0]]),
                                small.shape[::-1])
        return float((np.diff(turned.sum(0)) ** 2).sum())
    upright = max(sharpness(d) for d in (-3, 0, 3))
    return float(np.log(max(max(sharpness(d) for d in (8, 11, 14, 17)), 1e-6) / max(upright, 1e-6)))


class _Table:
    """Measurements of a line's words beside the metrics of every font: arrays (word, font)."""

    def __init__(self, line):
        self.where = [i for i, w in enumerate(line.words)
                      if w.text and (shaped(w.text) or all(c in CHAR_INDEX for c in w.text))
                      and w.x1 - w.x0 > 1 and w.bottom - w.top > 1]
        self.length = len(line.words)
        self.words = [line.words[i] for i in self.where]
        if not self.words:
            return
        metrics = catalog.metrics
        extent, top, bottom, area = [], [], [], []
        for word in self.words:
            if shaped(word.text):              # Letters join, so whole words are measured
                rows = np.array([measure(word.text, f) if f.devanagari else (np.nan,) * 6
                                 for f in catalog.fonts])
                extent.append(rows[:, 2] - rows[:, 1])
                top.append(rows[:, 3])
                bottom.append(rows[:, 4])
                area.append(rows[:, 5])
                continue
            glyphs = metrics[:, [CHAR_INDEX[c] for c in word.text]]
            pen = np.concatenate([np.zeros((len(metrics), 1)),
                                  np.cumsum(glyphs[:, :, 0], 1)[:, :-1]], 1)
            extent.append((pen + glyphs[:, :, 2]).max(1) - (pen + glyphs[:, :, 1]).min(1))
            top.append(glyphs[:, :, 3].max(1))
            bottom.append(glyphs[:, :, 4].min(1))
            area.append(glyphs[:, :, 5].sum(1))
        self.extent, self.top, self.bottom, self.area = map(np.stack, (extent, top, bottom, area))
        self.gaps = np.array([gaps(w.text) for w in self.words], float)
        self.width = np.array([w.x1 - w.x0 for w in self.words])
        self.y0 = np.array([w.top for w in self.words])
        self.y1 = np.array([w.bottom for w in self.words])
        self.ink = np.array([w.alpha.sum() / line.scale ** 2 for w in self.words])
        self.weight = np.sqrt([len(clusters(w.text)) for w in self.words]) / 2
        lean = np.array([_lean(w) for w in self.words])[:, None]
        # Upright words are not set in italic, nor the other way round.
        self.slant = SLANT * np.clip(np.where(catalog.italic, -lean, lean) / .15, 0, 1)
        if (self.weight @ lean[:, 0]) / self.weight.sum() < -.15:
            # In an upright line only a word that clearly leans can be italic.
            self.slant = self.slant + catalog.italic * 5 * SLANT * np.clip((.05 - lean) / .2, 0, 1)

    def solve(self, extent, top, bottom, freedom, across=.35):
        """Least-squares size, letter spacing and stretch for each column of the metrics."""
        if freedom == STRETCHED:
            size, _, _ = self.solve(extent, top, bottom, FIXED, 1e-6)
            natural = size * extent
            stretch = (natural * self.width[:, None]).sum(0) / (natural ** 2).sum(0)
            return size, np.zeros_like(size), np.clip(stretch, .5, 1.7)
        ridge = .02 if freedom == SPACED else 1e6
        m, y = np.concatenate([top, bottom]), np.concatenate([self.y0, self.y1])
        dm, dy = m - m.mean(0), (y - y.mean())[:, None]
        gaps, width = self.gaps[:, None], self.width[:, None]
        zz = (dm ** 2).sum(0) + across * (extent ** 2).sum(0)
        zy = -(dm * dy).sum(0) + across * (extent * width).sum(0)
        zs = across * (extent * gaps).sum(0)
        ss = across * (gaps ** 2).sum() + ridge
        sy = across * (gaps * width).sum()
        det = zz * ss - zs ** 2
        size = (zy * ss - zs * sy) / det
        return np.where(size > 0, size, np.nan), (zz * sy - zs * zy) / det, np.ones_like(size)

    def spread(self, faces):
        """Give words that could not be measured the face of their neighbour."""
        known = dict(zip(self.where, faces))
        return [known[min(known, key=lambda k: abs(k - i))] for i in range(self.length)]


def _suggest(table, families, ease=1.0):
    """Try the size and spacing implied by each face on its whole family.

    Returns (loss, family, face of each word, freedom), best first.
    """
    t, words, found = table, len(table.words), []
    plain, _, _ = t.solve(t.extent, t.top, t.bottom, FIXED, .05)
    free, spaced, _ = t.solve(t.extent, t.top, t.bottom, SPACED)
    tall_only, _, stretched = t.solve(t.extent, t.top, t.bottom, STRETCHED)
    several = t.gaps > 0
    for k, (_, _, rows) in enumerate(families):
        trials = []                            # size, spacing, stretch, face it came from, freedom
        for j, f in enumerate(rows):
            if np.isfinite(plain[f]):
                trials.append((plain[f], 0.0, 1.0, j, FIXED))
                if t.gaps.sum() > 2:
                    rest = (t.width - plain[f] * t.extent[:, f])[several] / t.gaps[several]
                    trials.append((plain[f], np.median(rest), 1.0, j, SPACED))
            if np.isfinite(free[f]) and t.gaps.sum() > 2:
                trials.append((free[f], spaced[f], 1.0, j, SPACED))
            if np.isfinite(tall_only[f]) and abs(stretched[f] - 1) > .015:
                trials.append((tall_only[f], 0.0, stretched[f], j, STRETCHED))
        if not trials:
            continue
        size = np.array([a[0] for a in trials])[None, :, None]
        spacing = np.array([a[1] for a in trials])[None, :, None]
        stretch = np.array([a[2] for a in trials])[None, :, None]
        above = t.y0[:, None, None] + size * t.top[:, None, rows]
        below = t.y1[:, None, None] + size * t.bottom[:, None, rows]
        own = np.concatenate([above, below])[:, np.arange(len(trials)), [a[3] for a in trials]]
        base = own.mean(0)[None, :, None]
        tall = np.sqrt(((above - base) ** 2 + (below - base) ** 2) / 2) / size
        wide = (t.width[:, None, None] - size * stretch * t.extent[:, None, rows] -
                spacing * t.gaps[:, None, None]) / size
        ink = np.log(np.maximum(t.ink[:, None, None], 1e-6) /
                     np.maximum(t.area[:, None, rows] * stretch * size ** 2, 1e-6))
        loss = _capped((tall / .014 / ease) ** 2, 12) + _capped((wide / .018 / ease) ** 2, 16) + \
            _capped((ink / .12 / ease ** .5) ** 2, 6) + _capped((spacing / size / .02) ** 2, 3) / words + \
            _capped((np.log(stretch) / .02) ** 2, STRETCH_COST) + t.slant[:, None, rows] / ease
        loss = np.where(np.isfinite(loss), loss, 1e3) * t.weight[:, None, None]
        low = loss.min(2).sum(0)
        for freedom in (FIXED, SPACED, STRETCHED):
            here = [i for i, a in enumerate(trials) if a[4] == freedom]
            for i in sorted(here, key=lambda i: low[i])[:2]:
                total, path = _path(loss[:, i])
                found.append((total, k, path, freedom))
    return sorted(found, key=lambda f: f[0])


@dataclass
class _Refined:
    total: float
    size: float
    spacing: float
    baseline: float
    stretch: float
    losses: np.ndarray                         # (word, face)
    ink: np.ndarray                            # The part of `losses` due to the amount of ink


def _refine(table, rows, path, freedom, ease=1.0):
    """Alternate between fitting size and spacing, and choosing the face of each word."""
    t, every = table, np.arange(len(table.words))
    for _ in range(2):
        own = rows[path]
        pick = lambda a: a[every, own][:, None]
        size, spacing, stretch = (float(v[0]) for v in t.solve(
            pick(t.extent), pick(t.top), pick(t.bottom), freedom))
        if not np.isfinite(size):
            return None
        above = t.y0[:, None] + size * t.top[:, rows]
        below = t.y1[:, None] + size * t.bottom[:, rows]
        chosen = np.concatenate([above[every, path], below[every, path]])
        base = float(np.median(chosen) if len(every) > 2 else chosen.mean())
        tall = np.sqrt(((above - base) ** 2 + (below - base) ** 2) / 2) / size
        wide = (t.width[:, None] - size * stretch * t.extent[:, rows] - spacing * t.gaps[:, None]) / size
        ink = np.log(np.maximum(t.ink[:, None], 1e-6) /
                     np.maximum(t.area[:, rows] * stretch * size ** 2, 1e-6))
        # Print and scanning can thicken or thin a whole line.
        spreading = float(np.clip(.6 * np.median(ink[every, path]), -.03, .2))
        ink = _capped(((ink - spreading) / .09 / ease ** .5) ** 2, 9)
        loss = _capped((tall / .012 / ease) ** 2, 12) + _capped((wide / .016 / ease) ** 2, 16) + ink + \
            .5 * (min(3.0, 3 * (1 - np.exp(-(spacing / size / .02) ** 2 / 3)))) / len(every) + \
            float(_capped((np.log(stretch) / .02) ** 2, STRETCH_COST)) + t.slant[:, rows] / ease
        good = np.isfinite(loss)
        loss = np.where(good, loss, 1e3) * t.weight[:, None]
        total, path = _path(loss)
    return _Refined(total, size, spacing, base, stretch, loss, np.where(good, ink, 0))


class _Shapes:
    """Drawings of a line's words in the likely faces of one family."""

    def __init__(self, line, table, fit, fonts, reshape=False):
        self.reshape = reshape                 # Compare outlines only, not sizes
        self.line, self.table, self.fit, self.fonts = line, table, fit, fonts
        self.pairs = {}

    def draw(self, words):
        for i in words:
            for j in np.argsort(self.fit.losses[i])[:FACES]:
                if (i, j) not in self.pairs and self.fit.losses[i, j] < 1e3:
                    self.pairs[i, j] = self._pair(self.table.words[i], self.fonts[j])

    def _pair(self, word, font):
        """The scanned and the drawn word on canvases of one size, at their true sizes."""
        seen = word.alpha
        zoom = min(1.0, (64 if self.reshape else 40) / max(1, seen.shape[0]))
        if zoom < 1:
            seen = cv2.resize(seen, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
        h, w = seen.shape
        if h < 4 or w < 3:
            return None
        k = self.line.scale * zoom
        # Opening a font at a size is slow, so draw at the nearest of a few sizes and rescale.
        size = max(8.0, STEP ** round(np.log(self.fit.size * k * 2) / np.log(STEP)))
        shrink = self.fit.size * k / size
        try:
            drawn = draw_tight(word.text, font, size, self.fit.spacing / self.fit.size * size,
                               self.fit.stretch)
        except OSError:
            return None
        if drawn is None:
            return None
        pad = 5
        dh, dw = max(1, round(drawn.shape[0] * shrink)), max(1, round(drawn.shape[1] * shrink))
        if self.reshape:
            dh, dw = h, w
        drawn = cv2.resize(drawn, (dw, dh), interpolation=cv2.INTER_AREA)
        a = np.zeros((max(h, dh) + 2 * pad, max(w, dw) + 2 * pad), np.float32)
        b = np.zeros_like(a)
        a[pad:pad+h, pad:pad+w] = seen
        b[pad:pad+dh, pad:pad+dw] = drawn
        if self.reshape:
            b = _align(b, a)
        a = cv2.copyMakeBorder(cv2.GaussianBlur(a, (0, 0), .9), 3, 3, 3, 3, cv2.BORDER_CONSTANT)
        return a, b

    def losses(self, blur):
        """Loss of each word and face. Faces that were not drawn are out of the question."""
        out = self.fit.losses.copy()
        drawn = {i for i, _ in self.pairs}
        for i in drawn:
            for j in range(out.shape[1]):
                if (i, j) not in self.pairs:
                    out[i, j] += 60 * self.table.weight[i]
        for (i, j), pair in self.pairs.items():
            if pair is not None:
                shape, ink = _difference(*pair, blur)
                out[i, j] += self.table.weight[i] * (
                    min(shape / RESIDUAL, 30) +
                    min((ink / (.16 if self.reshape else .08)) ** 2, 9) - self.fit.ink[i, j])
        return out


def _align(drawn, seen):
    """Shear and scale a drawing onto the scan, as remaining perspective would."""
    matrix = np.eye(2, 3, dtype=np.float32)
    try:
        _, matrix = cv2.findTransformECC(seen, drawn, matrix, cv2.MOTION_AFFINE, (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4), None, 5)
    except cv2.error:                          # The shapes have too little in common
        return drawn
    if np.abs(matrix[:, :2] - np.eye(2)).max() > .2:
        return drawn
    return cv2.warpAffine(drawn, matrix, seen.shape[::-1],
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def _difference(seen, drawn, blur):
    """Squared difference after the best shift, and the log ratio of the amounts of ink."""
    if blur:
        # Thin strokes fade when blurred. Measuring scales ink to full strength; do the same.
        drawn = cv2.GaussianBlur(drawn, (0, 0), blur)
        dark = drawn[drawn > .5 * drawn.max()]
        k = int(.85 * (dark.size - 1))         # The 85th percentile, without sorting everything
        strong = float(np.partition(dark, k)[k]) if dark.size else 1.0
        drawn = np.minimum(drawn / max(.3, strong), 1)
    drawn = cv2.GaussianBlur(drawn, (0, 0), .9)
    same = float(cv2.matchTemplate(seen, drawn, cv2.TM_CCORR).max())
    energy = float((seen * seen).sum() + (drawn * drawn).sum())
    return (energy - 2 * same) / max(energy, 1e-6), \
        float(np.log(max(float(seen.sum()), 1e-6) / max(float(drawn.sum()), 1e-6)))


def draw_tight(text, font, size, spacing=0.0, stretch=1.0):
    """Ink coverage of a word cropped to its ink."""
    from .render import coverage
    alpha, _ = coverage([(text, 0.0)], font, size, spacing, stretch)
    rows, cols = np.flatnonzero(alpha.max(1) > .4), np.flatnonzero(alpha.max(0) > .4)
    if not len(rows):
        return None
    return alpha[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
