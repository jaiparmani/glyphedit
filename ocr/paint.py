"""Apply edits to a page: erase old ink, then place kept, reused and new words."""
import os
from collections import Counter
from functools import cached_property
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher

import cv2
import numpy as np

from . import geometry as geo
from . import press as presses
from . import registry
from . import shaping
from . import typography as typo
from .camera import Jpeg
from .catalog import CHAR_INDEX, catalog
from .engines import fontmatch, inpaint
from .engines.inpaint import wide_blur
from .engines.render import advances, coverage, soften, warp
from .interfaces import Finish, Match, Placed, Style

HOSTED = os.environ.get("GLYPHEDIT_HOSTED") == "1"
SPRITE = 3.0                                   # Sprite pixels per rectified pixel


@dataclass
class Printed:
    """A word on the page, in its region's rectified space."""
    text: str
    x0: float
    x1: float
    top: float
    bottom: float
    row: int
    face: object = None                        # Font this word is printed in, once matched


@dataclass
class Row:
    text: str
    words: list
    line: typo.Line                            # Measured in its own sub-quad
    x: float                                   # Offset and scale into region space
    y: float
    k: float
    baseline: float = 0.0
    ground: object = None                      # The picture or stamp that it is printed on


@dataclass
class Model:
    """Everything measured about a region. Built once and cached."""
    quad: np.ndarray
    width: float
    height: float
    rows: list
    style: Style
    matches: list
    finish: Finish
    insets: tuple
    ink: np.ndarray
    sag: float = 0.0
    light: float = 0.0                         # How strongly shadows on the paper reach the ink
    collect: object = None                     # Finds the printed letters, see harvest()
    paper: tuple | None = None                 # Text-free background, see background()
    press: object = None                       # How ink sits on this page, see printing()
    measured: dict = field(default_factory=dict)

    @property
    def pictured(self):
        return any(r.ground is not None for r in self.rows)

    @cached_property
    def glyphs(self):
        """(font id, character): Glyph. Slow to collect, and not needed to measure a style."""
        return self.collect() if self.collect else {}


@dataclass
class Painted:
    pixels: np.ndarray
    x: int
    y: int
    overflow: bool
    reused: float


def _hex(colour):
    return "#%02x%02x%02x" % tuple(int(round(float(np.clip(c, 0, 255)))) for c in colour)


def _rgb(text):
    return np.array([int(text[i:i+2], 16) for i in (1, 3, 5)], np.float32)


def rows_of(image, quad, lines, sag=0.0):
    """Measure a region's lines in the region's own rectified space."""
    back = np.linalg.inv(geo.homography(quad))
    rows = []
    for text, line_quad in lines:
        box = geo.project(back, line_quad)
        x0, y0, x1, y1 = *box.min(0), *box.max(0)
        sub = geo.sub_quad(quad, x0, y0, x1, y1)
        line = typo.measure(image, sub, text, sag)
        ground = _ground(image, line)
        if ground is not None:                 # Measured again as if it stood on plain paper
            for _ in range(4):                 # Letters on the picture that the outline left out
                if not ground.missed:
                    break
                box = geo.project(back, ground.missed)
                (x0, y0), (x1, y1) = np.minimum((x0, y0), box.min(0)), np.maximum((x1, y1), box.max(0))
                sub = geo.sub_quad(quad, x0, y0, x1, y1)
                ground = _ground(image, replace(line, quad=sub, width=geo.size(sub)[0],
                                                height=geo.size(sub)[1])) or replace(ground, missed=[])
            line = typo.measure(ground.on(image), sub, text, sag)
            line.ink, line.paper = ground.ink, ground.paper
        k = (x1 - x0) / line.width
        words = [Printed(w.text, x0 + w.x0 * k, x0 + w.x1 * k, y0 + w.top * k,
                         y0 + w.bottom * k, len(rows)) for w in line.words]
        rows.append(Row(text, words, line, x0, y0, k, ground=ground))
    return rows


@dataclass
class Ground:
    """A picture, or a large stamp, that a line is printed on."""
    level: np.ndarray                          # The place as if the text were on plain paper
    hole: np.ndarray                           # What the letters cover
    x: int
    y: int
    ink: np.ndarray                            # On paper of this colour
    paper: np.ndarray
    through: float                             # How much the picture also colours the ink, 0 to 1
    lines: tuple | None                        # Paper, ink and way to the other ink, if it is a thin stamp
    missed: list                               # Corners of letters outside the line's outline

    def on(self, image):
        out = image.copy()
        out[self.y:self.y+self.level.shape[0], self.x:self.x+self.level.shape[1]] = self.level
        return out


def _ground(image, line):
    """Look for a picture behind a line, and tell its ink from the picture. None on plain paper.

    A stroke is narrow, so taking away everything narrow with the colour of the ink leaves the
    picture. What is ink then follows from the picture right beside it, not from one paper colour.
    """
    axis = line.paper - line.ink
    contrast = float(np.linalg.norm(axis))
    if contrast < 60 or line.height < 8 or not line.words:
        return None
    room = int(.4 * line.height) + 4
    x0, y0, x1, y1 = geo.bbox(line.quad, image.shape, room)
    x0, x1 = max(0, x0 - int(line.height)), min(image.shape[1], x1 + int(line.height))
    view = image[y0:y1, x0:x1]
    if min(view.shape[:2]) < 12:
        return None
    pixels = view.astype(np.float32)
    inside = geo.fill(view.shape, [line.quad], (x0, y0)) > 0
    size = 2 * int(np.clip(.75 * _stroke(line) + 2, max(2, .12 * line.height), max(3, .2 * line.height))) + 1
    shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    soft = cv2.GaussianBlur(pixels, (0, 0), .7)
    behind = np.dstack([cv2.morphologyEx(soft[..., c], cv2.MORPH_CLOSE if axis[c] > 0 else cv2.MORPH_OPEN, shape)
                        for c in range(3)])
    ys, xs = np.nonzero(inside & ((line.paper - behind) @ axis < .6 * contrast ** 2))
    if len(ys) < 50:
        return None
    pick = slice(None, None, 1 + len(ys) // 6000)
    ys, xs = ys[pick], xs[pick]
    v, u = (np.arange(n, dtype=np.float32) / 100 for n in view.shape[:2])
    v, u = v[:, None] + 0 * u, u[None] + 0 * v[:, None]
    terms = np.dstack([np.ones_like(u), v, u, v * v, v * u, u * u])
    seen = behind[ys, xs]                      # Plain paper may still change smoothly
    fit = np.linalg.lstsq(terms[ys, xs], seen, rcond=None)[0].astype(np.float32)
    off, wide = seen - terms[ys, xs] @ fit, behind - terms @ fit
    tint = axis - axis.mean()                  # Compression spreads the colour of coloured letters around them
    if np.linalg.norm(tint) > 40:
        tint = tint / np.linalg.norm(tint)
        off, wide = (v - (v @ tint)[..., None] * tint for v in (off, wide))
    apart = lambda v: (np.percentile(v, 95, 0) - np.percentile(v, 5, 0)).max()
    if line.other is None and apart(off) < VARIED and apart(off @ inpaint.HUES[1:].T) < .6 * VARIED:
        # A bar of a large stamp may take little room. It is known by its colour and its width.
        hue = np.abs(wide @ inpaint.HUES[1:].T).max(2)
        bars = cv2.morphologyEx(((hue > .4 * VARIED) & inside).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        if bars.sum() < .15 * line.height ** 2:
            return None
    grain = 1.4826 * float(np.median(np.abs(pixels - cv2.GaussianBlur(pixels, (0, 0), 1.2)) @ LUMA))
    ink, paper, through = np.float32(line.ink), np.float32(line.paper), 0.0
    here = lambda: ink * ((behind + 4) / (paper + 4)) ** through
    small = np.ones((3, 3), np.uint8)
    lines = None
    if line.other is not None:                 # The strokes of a stamp may be as narrow as letters
        text, stamp = typo.unmix(pixels - line.paper, line.ink - line.paper, line.other)
        alone = ((stamp > .3) & (text < .3)).astype(np.uint8)
        if cv2.morphologyEx(alone, cv2.MORPH_OPEN, shape).sum() < .06 * alone.sum():
            lines = line.paper, line.ink, line.other
    for turn in range(3 if lines is None else 1):   # A thin stamp is told from the text already
        way = behind - here()
        reach = np.maximum((way ** 2).sum(2), .2 * contrast ** 2)
        alpha = ((behind - pixels) * way).sum(2) / reach
        # Lines of the picture are paler than ink, or of another colour.
        size_ = np.linalg.norm(behind - pixels, axis=2)
        beside = np.linalg.norm(behind - pixels - alpha[..., None] * way, axis=2)
        like = (alpha > .15) & (beside < .45 * size_ + 3 * grain + 6)
        if turn == 0 and lines is not None:
            alpha, like = text, (text > .15) & (text > stamp)
        strong = like & (alpha > .6)
        # Whole strokes with their soft edge, but nothing more: every pixel beside them is worth keeping.
        count, names = cv2.connectedComponents((like & (alpha > .4)).astype(np.uint8), connectivity=8)
        letter = np.zeros(count, bool)
        letter[names[strong]] = True
        letter[0] = False
        hole = cv2.dilate(letter[names].astype(np.uint8), small)
        for _ in range(max(1, round(.03 * line.height))):
            hole |= cv2.dilate(hole, small) & (alpha > .12)
        hole = hole > 0
        if not .01 < hole.mean() < .75:
            return None
        behind = _filled(view, hole, hole, lines, False)
        core = strong & (cv2.erode((alpha > .8).astype(np.uint8), small) > 0) & inside
        if core.sum() < 40:
            core = strong & inside
        if core.sum() < 12:
            return None
        # The ink is told where the ground is lightest, or darkest under light letters.
        under = cv2.GaussianBlur(behind, (0, 0), 1)[core]
        light, seen = under @ LUMA * np.sign(axis @ LUMA or 1), pixels[core]

        def colours(some):
            full = (np.median(under[some], 0) - seen[some]) @ axis   # Thin strokes are mixed with the ground
            return np.median(under[some], 0).astype(np.float32), \
                np.median(seen[some][full >= np.percentile(full, 60)], 0).astype(np.float32)
        paper, ink = colours(light >= np.percentile(light, 75))
        if axis @ LUMA > 0:                    # Does the picture darken the ink, as a stamp on top does?
            low, high = np.percentile(light, (1, 90))
            dark = light < low + .3 * (high - low)
            other = colours(dark if dark.sum() > 12 else light <= np.percentile(light, 25))
            x, y = (np.log((m + 6) / (n + 6)) for m, n in zip(other, (paper, ink)))
            through = float(np.clip(2 * (x @ y) / max(x @ x, 1e-6) - .6, 0, 1)) if x @ x > .1 else 0.0
            if lines is not None:                          # There is too little of a thin line to tell. Stamps let ink through
                through = 1.0
    way = behind - here()
    alpha = np.where(hole, ((behind - pixels) * way).sum(2) / np.maximum((way ** 2).sum(2), .2 * contrast ** 2), 0)
    # Beside the letters only grain is left of the page. Compression lets the picture's colour bleed
    # into them, which belongs to this place and not to the ink: only light and dark is kept.
    usual = np.where(hole[..., None], behind, cv2.GaussianBlur(behind, (0, 0), 1))
    left = (pixels - usual + alpha[..., None] * way) @ LUMA
    room = 3 * grain + 1 + 12 * hole
    left = np.clip(left, -room, room)[..., None]
    level = paper + left + alpha[..., None] * (ink - paper)
    return Ground(np.clip(np.round(level), 0, 255).astype(np.uint8), hole, x0, y0, ink, paper, through, lines,
                  _missed(alpha > .5, line, x0, y0))


def _missed(ink, line, x0, y0):
    """Corners of the letters that belong to a line but lie partly or wholly outside its outline."""
    back = np.linalg.inv(geo.homography(line.quad))
    height, a, b = line.height, 0.0, line.width
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    boxes = []
    for x, y, w, h, area in stats[1:]:
        box = geo.project(back, np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float) + (x0, y0))
        (u0, v0), (u1, v1) = box.min(0), box.max(0)
        if area >= 4 and v1 - v0 < 1.4 * height and .12 * height < (v0 + v1) / 2 < .88 * height:
            boxes.append((u0, v0, u1, v1))
    for order in (sorted(boxes), sorted(boxes, reverse=True)):
        for u0, _, u1, _ in order:             # On from the end as long as no word space comes
            if a - .16 * height < u0 < b + .16 * height and a - .16 * height < u1 or \
                    a - .16 * height < u1 < b + .16 * height:
                a, b = min(a, u0), max(b, u1)
    own = [q for q in boxes if q[0] >= a - 1 and q[2] <= b + 1]
    if not own:
        return []
    top, bottom = min(q[1] for q in own), max(q[3] for q in own)
    top, bottom = min(0, max(top, -.35 * height)), max(height, min(bottom, 1.35 * height))
    if max(-a, b - line.width, -top, bottom - height) < 1:
        return []
    return geo.project(geo.homography(line.quad), np.array([[a, top], [b, top], [b, bottom], [a, bottom]])).tolist()


VARIED = 55                                    # Colours apart that a picture has behind a line


def _on_paper(image, rows):
    """The page with the pictures behind these rows taken away."""
    for row in rows:
        if row.ground is not None:
            image = row.ground.on(image)
    return image


def _baseline(row, size):
    """Baseline that best explains where the words sit, in region pixels."""
    values = []
    for word in row.words:
        if shaping.shaped(word.text):
            _, _, _, top, bottom, _ = shaping.measure(word.text, word.face)
            if np.isfinite(top):
                values += [word.top + size * top, word.bottom + size * bottom]
            continue
        table = catalog.metrics[catalog.row[word.face.id]]
        known = [CHAR_INDEX[c] for c in word.text if c in CHAR_INDEX]
        if known:
            values += [word.top + size * table[known, 3].max(),
                       word.bottom + size * table[known, 4].min()]
    return float(np.median(values)) if values else row.y + row.line.height * row.k * .8


def identify(lines, others=(), top=5):
    """Find the font of a region's lines. `others` yields readings of similar lines nearby.

    Returns matches, best first. The `faces` of a match list the font of every word, by line.
    """
    matcher = registry.get("fonts")
    fonts = catalog.offered(any(isinstance(v, typo.Line) and shaping.shaped(v.text) for v in lines))
    known = [matcher.read(line, fonts) if isinstance(line, typo.Line) else line for line in lines]
    readings = [r for r in known if r]
    if not readings:
        raise ValueError("No font covers the characters in this text.")
    # The richest line carries the most evidence. The others and the page add theirs.
    readings.sort(key=lambda r: -r.evidence)
    votes = list(readings[1:4])
    for other in others:
        if len(votes) >= 4:
            break
        ranked = matcher.settle(readings[0], votes)
        if len(ranked) > 1 and ranked[1].total - ranked[0].total > 25 or \
                len(ranked) > 1 and votes and ranked[1].total - ranked[0].total > 12:
            break                              # Already clear
        if other:
            votes.append(other)
    matches = []
    for fit in matcher.settle(readings[0], votes)[:top]:
        own = [next((f for f in r.fits if f.family == fit.family), None) if r else None
               for r in known]
        found = [f for f in own if f]
        faces, letters = [], {}
        for f in found:
            for face in f.faces:
                letters[face.id] = letters.get(face.id, 0) + 1
        usual = catalog.get(max(letters, key=letters.get))
        damaged = np.median([f.loss for f in found]) > 1.5 * fontmatch.WORN
        for f in own:                          # Broken letters say little about the weight of a word
            faces.append(usual if not f else f.faces if not damaged else
                         [g if g.italic != usual.italic else usual for g in f.faces])
        matches.append(Match(usual, fontmatch.score(np.median([f.loss for f in found])),
                             float(np.median([f.size for f in found])),
                             float(np.median([f.spacing for f in found])),
                             float(np.median([f.stretch for f in found])), fit.baseline, faces))
    return matches


def _main(match, rows):
    """The face of a match that covers most letters."""
    count = {}
    for row, faces in zip(rows, match.faces):
        for word, face in zip(row.words, faces if isinstance(faces, list) else [faces] * 999):
            count[face.id] = count.get(face.id, 0) + len(word.text)
    return catalog.get(max(count, key=count.get)) if count else match.font


def analyse(image, region, lines, matches=None):
    """Build the model for a region from its lines, given as (text, quad)."""
    catalog.ensure()
    quad = geo.as_quad(region["quad"])
    width, height = geo.size(quad)
    sag = region.get("sag", 0.0)
    rows = rows_of(image, quad, lines, sag)
    samples = [r.line for r in rows if r.words]
    if not samples:
        raise ValueError("No printed text could be measured here.")
    if matches is None:
        matches = identify([r.line if r.words else None for r in rows])
        unit = 1.0
    else:                                      # Measured on the page, in page pixels
        unit = 1 / float(np.median([r.k for r in rows]))
    samples.sort(key=lambda l: -len(l.text))
    ink = np.median([s.ink for s in samples], 0)
    k = float(np.median([r.k for r in rows])) * unit
    styles, matches = [], [replace(m) for m in matches]
    for match in reversed(matches):            # The best match comes last and sets the faces
        for row, faces in zip(rows, match.faces):
            for i, word in enumerate(row.words):
                word.face = faces[min(i, len(faces) - 1)] if isinstance(faces, list) else faces
        match.font = _main(match, rows)
        size = match.size * k
        bases = [_baseline(r, size) for r in rows]
        gap = float(np.median(np.diff(bases))) if len(bases) > 1 else size * 1.2
        spacing = match.letter_spacing * k
        match.style = Style(match.font.id, round(size, 2), _hex(ink),
                            round(spacing, 2) if abs(spacing) > .004 * size else 0.0,
                            round(gap, 2), round(bases[0], 2), region["align"],
                            round(match.stretch, 4))
        styles.append(match.style)
    style = matches[0].style
    for row in rows:
        row.baseline = _baseline(row, style.size)
    insets = (max(0.0, min(w.x0 for r in rows for w in r.words)),
              max(0.0, width - max(w.x1 for r in rows for w in r.words)))
    model = Model(quad, width, height, rows, style, matches, Finish(), insets, ink, sag)
    flat = _on_paper(image, rows)
    model.light = _lighting(flat, model)
    model.finish = _calibrate(flat, model)
    model.measured = dict(blur=round(model.finish.blur, 2), slant=round(_slant(samples[0]), 1),
                          stroke=round(_stroke(samples[0]) * k, 2),
                          line_spacing=style.line_height if len(rows) > 1 else None)
    return model


def face_for(model, style, source):
    """The font for new text that takes the place of the printed word `source`.

    A line can mix weights and italics. They survive when another font is chosen, unless the
    user turns that off.
    """
    chosen = catalog.get(style.font_id)
    if source is None or not style.mixed:
        return chosen
    for match in model.matches:
        if match.font.id == chosen.id:
            faces = match.faces[source.row]
            i = next((i for i, w in enumerate(model.rows[source.row].words) if w is source), 0)
            return faces[min(i, len(faces) - 1)] if isinstance(faces, list) else faces
    usual, own = model.matches[0].font, source.face
    if own.id == usual.id:
        return chosen
    weight = max(own.weight, chosen.weight) if own.weight > usual.weight else \
        min(own.weight, chosen.weight) if own.weight < usual.weight else chosen.weight
    italic = own.italic if own.italic != usual.italic else chosen.italic
    family = [f for f in catalog.fonts if f.family == chosen.family]
    return min(family, key=lambda f: (f.italic != italic, abs(f.weight - weight),
                                      f.style != chosen.style, len(f.style)))


def _lighting(image, model):
    """Learn whether light and shadow on the paper also change the ink: 0 (no) to 1 (fully)."""
    luma = np.float32([.299, .587, .114])
    ink, paper = [], []
    for row in model.rows:
        line = row.line
        crop = geo.rectify(image, line.quad, line.pad, line.scale, line.sag)[
            :line.alpha.shape[0], :line.alpha.shape[1]] @ luma
        alpha = line.alpha[:crop.shape[0], :crop.shape[1]]
        core = cv2.erode((alpha > .8).astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
        clear = cv2.dilate((alpha > .08).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
        step = max(8, int(line.height * line.scale * .6))
        for x in range(0, crop.shape[1] - step // 2, step):
            a, b = core[:, x:x+step], clear[:, x:x+step]
            if a.sum() > 12 and b.sum() > 12:
                ink.append(np.median(crop[:, x:x+step][a]))
                paper.append(np.median(crop[:, x:x+step][b]))
    if len(ink) < 4:
        return 0.0
    x, y = np.log(np.array(paper) + 4), np.log(np.array(ink) + 4)
    if np.ptp(np.percentile(x, (5, 95))) < .1:
        return 0.0
    related = np.corrcoef(x, y)[0, 1]
    slope = np.polyfit(x, y, 1)[0]
    return float(np.clip(slope, 0, 1)) if related > .6 and slope > .15 else 0.0


def _slant(line):
    """Angle in degrees that makes the upright strokes most vertical."""
    best = (0, 0.0)
    alpha = line.alpha
    h, w = alpha.shape[:2]
    for degrees in np.arange(-6, 24.1, 1.5):
        shear = np.tan(np.radians(degrees))
        matrix = np.float32([[1, shear, -shear * h / 2], [0, 1, 0]])
        columns = cv2.warpAffine(alpha, matrix, (w, h)).sum(0)
        sharp = float((np.diff(columns) ** 2).sum())
        if sharp > best[0]:
            best = (sharp, float(degrees))
    return best[1]


def _stroke(line):
    solid = (line.alpha > .5).astype(np.uint8)
    distance = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
    ridge = (distance >= cv2.dilate(distance, np.ones((3, 3)))) & (solid > 0)
    return float(np.median(distance[ridge]) * 2 / line.scale) if ridge.any() else 0.0


def _calibrate(image, model):
    """Find the blur and ink gain that turn drawn words into the scanned ones."""
    style = model.style
    trials = []
    words = sorted((w for r in model.rows for w in r.words), key=lambda w: -len(w.text))[:4]
    for word in words:
        pad = 3
        sub = geo.sub_quad(model.quad, word.x0, word.top, word.x1, word.bottom, model.sag)
        seen, _, _ = typo.separate(geo.rectify(image, sub, pad), model.ink)
        k = 4
        alpha, _ = coverage([(word.text, 0)], word.face, style.size * k, style.letter_spacing * k,
                            style.stretch)
        solid = alpha > .4
        rows, cols = np.flatnonzero(solid.any(1)), np.flatnonzero(solid.any(0))
        if not len(rows):
            continue
        alpha = alpha[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
        inner = (max(1, seen.shape[1] - 2*pad), max(1, seen.shape[0] - 2*pad))
        drawn = cv2.copyMakeBorder(cv2.resize(alpha, inner, interpolation=cv2.INTER_AREA),
                                   pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        trials.append((seen[:drawn.shape[0], :drawn.shape[1]], drawn))
    if not trials:
        return Finish(.5, 0)
    # Averaged over a whole outline, sensor noise and paper texture cancel out.
    def profile(shapes):
        rows = np.stack([typo.edge_profile(a) for a in shapes])
        known = ~np.isnan(rows)
        return np.where(known.any(0), np.nansum(rows, 0) / np.maximum(known.sum(0), 1), np.nan)
    target = profile(a for a, _ in trials)
    best = None
    thickness = max(1.0, _stroke(model.rows[0].line) * model.rows[0].k)
    for sigma in (0, .3, .4, .5, .6, .7, .85, 1, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 4):
        if best and sigma > .5 * thickness:    # Such text would be unreadable
            break
        soft = [cv2.GaussianBlur(b, (0, 0), sigma) if sigma else b for _, b in trials]
        both = profile(soft) - target
        if np.isnan(both).all():
            continue
        # The blur must also leave as much solid ink, or thin strokes just fade away.
        lost = np.isnan(profile(soft)) & ~np.isnan(target)
        error = np.nanmean(both ** 2) + .05 * lost.sum()
        if best is None or error < best[0]:
            best = (error, sigma, soft)
    if best is None:
        return Finish(.5, 0)
    gain = sum(a.sum() for a, _ in trials) / max(1e-6, sum(b.sum() for b in best[2]))
    grain = typo.grain(image, geo.sub_quad(model.quad, 0, 0, model.width, model.height))
    return Finish(best[1], grain, float(np.clip(gain, .95, 1.15)))


# Letters already printed on the page ---------------------------------------------------------


@dataclass
class Glyph:
    alpha: np.ndarray                          # At SPRITE scale, for model.style.size
    rest: np.ndarray                           # What flat ink misses, see _rest()
    left: float                                # Ink offset from the pen, region pixels
    top: float                                 # Ink offset from the baseline (negative is up)
    width: float
    likeness: float
    heavy: float = 0.0                         # Log of its ink relative to the matched font
    phase: tuple | None = None                 # Its place between whole pixels, on upright pages
    seen: np.ndarray = None                    # Ink with its own light and dark spots
    mass: float = 0.0                          # Log of that relative to the matched font
    level: float = 0.0                         # What to add to `mass` to match the other letters

    def even(self):
        """Coverage as dark as the line's usual letter."""
        more = np.expm1(self.level)
        return np.clip(self.alpha + more * self.seen, 0, max(1.08, float(self.alpha.max()))) if more else self.alpha


ENOUGH = 4                                     # Good examples of a letter to choose the best from


def harvest(image, model, neighbours):
    """Collect clean single letters printed in this style, for each face of the region.

    `neighbours` are (rows, quad) of other lines that may share the style. Every letter is
    checked against the matched font, so misread text and other styles are left out.
    """
    image = _on_paper(image, [*model.rows, *(r for rows, *_ in neighbours for r in rows)])
    style = model.style
    faces = {w.face.id: w.face for r in model.rows for w in r.words}
    found, usual, tried = {}, {}, Counter()
    middle = model.quad.mean(0)
    # Letters printed nearby look most alike, and a few examples of each are enough to choose from.
    neighbours = sorted(neighbours, key=lambda v: np.hypot(*(v[1].mean(0) - middle)))
    for rows, quad, sag in [(model.rows, model.quad, model.sag), *neighbours]:
        for row in rows:
            for face in faces.values():
                own = quad is model.quad
                words = [w for w in row.words if not own or w.face.id == face.id]
                if not words or all((face.id, c) in found and found[face.id, c].likeness > .97
                                    for w in words for c in w.text):
                    continue
                ratio, base = 1.0, row.baseline
                if not own:
                    size = _size(row, catalog.metrics[catalog.row[face.id]])
                    if not size or abs(size / style.size - 1) > .05 or \
                            np.abs(row.line.ink - model.ink).max() > 45:
                        continue
                    ratio = style.size / size
                    table = catalog.metrics[catalog.row[face.id]]
                    ends = [v for w in words if not shaping.shaped(w.text) for ids in [[CHAR_INDEX[c] for c in w.text
                                                          if c in CHAR_INDEX]] if ids
                            for v in (w.top + size * table[ids, 3].max(),
                                      w.bottom + size * table[ids, 4].min())]
                    base = float(np.median(ends)) if ends else 0.0
                    if not np.isfinite(base):
                        continue
                if own:
                    usual.setdefault(face.id, [])
                elif not usual.get(face.id):
                    continue
                for word in words:
                    if not own and all(tried[face.id, c] >= ENOUGH for c in word.text):
                        continue
                    for char, glyph in _letters(image, quad, word, base, face, style, ratio,
                                                row.line, sag, model.finish,
                                                _rgb(style.color), model.light):
                        # A letter of another weight has the right outline but too much or too
                        # little ink, compared with the letters of the region itself.
                        if own:
                            usual[face.id].append(glyph.heavy)
                        elif abs(glyph.heavy - np.median(usual[face.id])) > .12:
                            continue
                        tried[face.id, char] += 1
                        known = found.get((face.id, char))
                        if known is None or glyph.likeness > known.likeness:
                            found[face.id, char] = glyph
    for face in faces:                         # One copy of a letter may be paler than the line
        own = [g for (f, _), g in found.items() if f == face]
        if len(own) >= 5:
            middle = np.median([g.mass for g in own])
            for glyph in own:
                off = float(np.clip(middle - glyph.mass, -.15, .15))
                glyph.level = np.sign(off) * max(0.0, abs(off) - .02)
    return found


def _cut(image, quad, word, pad, scale, sag):
    """A word at `scale` samples per region pixel.

    On a tilted page the near end of a line covers more page pixels than the far end, so the
    word's own size on the page is not its size in the region.
    """
    sub = geo.sub_quad(quad, word.x0, word.top, word.x1, word.bottom, sag)
    width, height = geo.size(sub)
    kx, ky = width / (word.x1 - word.x0), height / (word.bottom - word.top)
    reach = int(np.ceil(pad * max(kx, ky, 1))) + 1
    crop = geo.rectify(image, sub, reach, scale)
    matrix = np.float32([[kx, 0, (reach - pad * kx) * scale], [0, ky, (reach - pad * ky) * scale]])
    size = (max(1, round((word.x1 - word.x0 + 2 * pad) * scale)),
            max(1, round((word.bottom - word.top + 2 * pad) * scale)))
    return cv2.warpAffine(crop, matrix, size, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def _size(row, table):
    top, bottom, y = [], [], []
    for word in row.words:
        ids = [CHAR_INDEX[c] for c in word.text if c in CHAR_INDEX and not shaping.shaped(word.text)]
        if ids:
            top += [table[ids, 3].max(), table[ids, 4].min()]
            y += [word.top, word.bottom]
    if len(y) < 2:
        return None
    m, y = np.array(top) - np.mean(top), np.array(y) - np.mean(y)
    return float(-(m * y).sum() / max(1e-9, (m ** 2).sum()))


def _letters(image, quad, word, base, font, style, ratio, line, sag, finish, colour, light):
    """Split a word whose letters do not touch. Yields (character, Glyph)."""
    table = catalog.metrics[catalog.row[font.id]]
    size, stretch = style.size, style.stretch
    ids = [CHAR_INDEX.get(c) for c in word.text]
    if None in ids:
        return
    pad = 2
    crop = _cut(image, quad, word, pad, SPRITE * ratio, sag)
    alpha, _, _ = typo.separate(crop, line.ink, line.other)
    rest = _rest(crop, alpha, colour, light) if line.other is None else np.zeros_like(crop, np.float32)
    upright = ratio == 1 and _upright(quad, sag)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > .35).astype(np.uint8))
    parts = sorted([(s[0], s[0] + s[2], [i]) for i, s in enumerate(stats)
                    if i and s[4] >= 3], key=lambda p: p[0])
    merged = []
    for a, b, ids_ in parts:                   # Dots and accents share columns with their letter
        if merged and min(b, merged[-1][1]) - max(a, merged[-1][0]) > .4 * min(
                b - a, merged[-1][1] - merged[-1][0]):
            last = merged[-1]
            merged[-1] = (min(a, last[0]), max(b, last[1]), last[2] + ids_)
        else:
            merged.append((a, b, ids_))
    if len(merged) != len(word.text):
        return
    for char, index, (a, b, members) in zip(word.text, ids, merged):
        own = np.isin(labels, members).astype(np.uint8)
        near = cv2.dilate(own, np.ones((7, 7), np.uint8)) > 0
        others = (labels > 0) & (own == 0)
        # Soft edges of the letters on either side would become specks beside this one.
        beside = (cv2.dilate(others.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & \
            (cv2.dilate(own, np.ones((3, 3), np.uint8)) == 0)
        ink = np.where(near & ~others & ~beside, alpha, 0).astype(np.float32)
        rows = np.flatnonzero(own.any(1))
        x0, x1 = max(0, a - 3), min(ink.shape[1], b + 3)
        y0, y1 = max(0, rows[0] - 3), min(ink.shape[0], rows[-1] + 4)
        ink = ink[y0:y1, x0:x1].copy()          # Do not keep the whole word in memory
        own_rest = _within(rest[y0:y1, x0:x1], own[y0:y1, x0:x1], others[y0:y1, x0:x1])
        phase = tuple((quad[0] + (word.x0 - pad + x0 / SPRITE, word.top - pad + y0 / SPRITE)) % 1) \
            if upright else None
        width = (b - a) / SPRITE
        expected = (table[index, 2] - table[index, 1]) * size * stretch
        tall = (rows[-1] + 1 - rows[0]) / SPRITE
        expected_tall = (table[index, 3] - table[index, 4]) * size
        if abs(width - expected) > .22 * expected + 1.5 or \
                abs(tall - expected_tall) > .18 * expected_tall + 1.5:
            continue
        drawn, _ = coverage([(char, 0)], font, size * SPRITE)
        solid = drawn > .4
        r, c = np.flatnonzero(solid.any(1)), np.flatnonzero(solid.any(0))
        if not len(r):
            continue
        drawn = cv2.resize(drawn[r[0]:r[-1]+1, c[0]:c[-1]+1], (b - a, rows[-1] + 1 - rows[0]),
                           interpolation=cv2.INTER_AREA if len(c) > b - a else cv2.INTER_LINEAR)
        own_ink = ink[rows[0]-y0:rows[-1]+1-y0, a-x0:b-x0]
        if finish.blur > .05:
            drawn = cv2.GaussianBlur(drawn, (0, 0), finish.blur * SPRITE)
        drawn = np.clip(drawn * finish.gain, 0, 1)
        p, q = (cv2.GaussianBlur(m, (0, 0), 1.8) for m in (own_ink, drawn))
        likeness = float((p * q).sum() / np.sqrt((p ** 2).sum() * (q ** 2).sum() + 1e-6))
        if likeness < .86:
            continue
        heavy = float(np.log(max(own_ink.sum(), 1e-6) / max(drawn.sum(), 1e-6)))
        top = (word.top - base - pad) * ratio + y0 / SPRITE
        axis = line.paper.astype(np.float32) - colour
        seen = ink - own_rest[..., :3] @ axis / max(float(axis @ axis), 400)
        mass = float(np.log(max(seen.sum(), 1e-6) / max(drawn.sum(), 1e-6)))
        yield char, Glyph(ink, own_rest, float(table[index, 1]) * size * stretch - (a - x0) / SPRITE, float(top),
                          width, likeness, heavy, phase, seen.astype(np.float32), mass)


# Layout -------------------------------------------------------------------------------------


@dataclass
class Token:
    text: str
    width: float                               # Ink width
    style: Style
    font: object
    source: Printed | None = None              # The printed word whose place it takes
    kept: Printed | None = None                # Set when the word itself did not change
    glyphs: list | None = None                 # (Glyph, x offset)
    lead: float = 0.0                          # Pen origin to ink left edge
    x: float = 0.0
    row: int = 0
    rise: float = 0.0                          # Baseline shift chosen for this word
    hidden: bool = False                       # Drawn elsewhere, but still takes up room


@dataclass
class Change:
    """New text for one word of a line. The style is None to match the line."""
    text: str
    style: Style | None = None
    rise: float = 0.0


def _default(style, model):
    """True while the user has not restyled the text."""
    auto = model.style
    return (style.font_id == auto.font_id and abs(style.size - auto.size) < .02 * auto.size and
            style.color.lower() == auto.color and abs(style.stretch - auto.stretch) < .005 and
            abs(style.letter_spacing - auto.letter_spacing) < .01 * auto.size and
            style.mixed == auto.mixed)


def _plan(text, model, changes=None, holes=()):
    """Pair every new word with the printed word it keeps or replaces.

    Returns rows of (text, source, unchanged, Change or None, hidden).
    """
    old = [w for r in model.rows for w in r.words]
    if changes is not None:                    # Single words of a line were edited
        row = []
        for i, word in enumerate(old):
            change = changes.get(i)
            if change is None:
                row.append((word.text, word, True, None, i in holes))
            else:
                row += [(t, word, False, change, False) for t in change.text.split()]
        return [row]
    rows = [row.split() for row in text.split("\n")]
    flat = [w for row in rows for w in row]
    pairs = [(None, False)] * len(flat)
    for kind, a0, a1, b0, b1 in SequenceMatcher(
            None, [w.text for w in old], flat, False).get_opcodes():
        for j in range(b0, b1):
            if kind == "equal":
                pairs[j] = (old[a0 + j - b0], True)
            elif kind == "replace":
                pairs[j] = (old[min(a0 + j - b0, a1 - 1)], False)
    out, at = [], 0
    for row in rows:
        out.append([(t, *pairs[at + i], None, False) for i, t in enumerate(row)])
        at += len(row)
    return out


def _token(text, source, same, change, hidden, near, model, style, renderer):
    """Prepare one word. `near` is the token before it, whose look new words share."""
    if change and change.style:
        style = change.style
    font = face_for(model, style, source or (near.source if near else None) or
                    next((w for r in model.rows for w in r.words), None))
    reuse = style.reuse and _default(style, model)
    rise = change.rise if change else 0.0
    if hidden or same and reuse:
        return Token(text, source.x1 - source.x0, style, font, source, source, hidden=hidden)
    lead = _lead(text, font, style)
    letters = [c for c in text if c.isalnum()]
    if reuse and letters and all((font.id, c) in model.glyphs for c in letters):
        table = catalog.metrics[catalog.row[font.id]]
        pens = advances(text, font)
        x, placed = 0.0, []
        for i, char in enumerate(text):
            step = ((pens[i+1] - pens[i]) * style.size + style.letter_spacing) * style.stretch
            glyph = model.glyphs.get((font.id, char))
            if glyph:
                placed.append((glyph, x))
                ink = (table[CHAR_INDEX[char], 2] - table[CHAR_INDEX[char], 1]) \
                    * style.size * style.stretch
                step += glyph.width - ink      # Follow the printed letter's own width
            else:
                placed.append((char, x))
            x += step
        drift = x - (pens[-1] * style.size + len(text) * style.letter_spacing) * style.stretch
        return Token(text, _extent(text, font, style) + drift, style, font, source, None, placed,
                     lead, rise=rise)
    return Token(text, _extent(text, font, style), style, font, source, None, None, lead, rise=rise)


def _edges(text, font):
    """White space the font leaves before and after a word, in em units."""
    if shaping.shaped(text):
        advance, left, right = shaping.measure(text, font)[:3]
        return float(np.nan_to_num(left)), float(np.nan_to_num(advance - right))
    table = catalog.metrics[catalog.row[font.id]]
    first, last = CHAR_INDEX.get(text[0]), CHAR_INDEX.get(text[-1])
    before = table[first, 1] if first is not None else 0
    after = table[last, 0] - table[last, 2] if last is not None else 0
    return float(np.nan_to_num(before)), float(np.nan_to_num(after))


def _lead(text, font, style):
    return _edges(text, font)[0] * style.size * style.stretch


def _extent(text, font, style):
    """Ink width of a word: its advance without the white space at either end."""
    before, after = _edges(text, font)
    return ((advances(text, font)[-1] - before - after) * style.size +
            shaping.gaps(text) * style.letter_spacing) * style.stretch


def _bearings(left, right, a_font, b_font, a_style, b_style):
    """White space the fonts leave after one word and before the next."""
    return _edges(left, a_font)[1] * a_style.size * a_style.stretch + \
        _edges(right, b_font)[0] * b_style.size * b_style.stretch


def _is_drawn(token, end):
    """Whether the letter at one end of a word (0 or -1) is drawn from the font, not taken from print."""
    return token.kept is None and not (token.glyphs and isinstance(token.glyphs[end][0], Glyph))


class _Spacer:
    """Gaps between words. Printed gaps are kept, also wide ones that act as tabs."""

    def __init__(self, model, style, font, renderer):
        self.model, self.scale = model, style.size / model.style.size
        auto = model.style
        self.next, self.line, seen = {}, {}, []
        for row in model.rows:
            start = len(seen)
            for a, b in zip(row.words, row.words[1:]):
                self.next[id(a)] = b
                seen.append(b.x0 - a.x1 - _bearings(a.text, b.text, a.face, b.face, auto, auto))
            if len(seen) - start > 3:          # Lines set to full width have gaps of their own
                self.line.update({id(a): float(np.median(seen[start:])) for a in row.words})
        natural = renderer.advance(" ", auto, model.matches[0].font) + \
            2 * auto.letter_spacing * auto.stretch
        close = [g for g in seen if g < max(2.2 * natural, .9 * auto.size)]
        spaced = style.letter_spacing == auto.letter_spacing and style.stretch == auto.stretch
        own = renderer.advance(" ", style, font) + 2 * style.letter_spacing * style.stretch
        usual = self.common = float(np.median(close)) if close else natural
        # Printed width of the words compared with the font's own
        self.true = float(np.clip(np.median([
            (w.x1 - w.x0) / max(1e-3, _extent(w.text, w.face, auto))
            for r in model.rows for w in r.words]), .85, 1.15))
        # The edge of printed ink is found a little inside its soft outline, so printed gaps come out
        # wider than the font's own. A drawn word has no such edge: its side of a gap is that much less.
        # A larger difference is how the text was set, not how it was measured.
        plain = max(natural, renderer.advance(" ", auto, model.matches[0].font))
        self.inside = usual - plain if 0 < usual - plain < .08 * auto.size else 0.0
        self.usual = usual * self.scale if spaced and (
            font.family == model.matches[0].font.family) else own + self.inside * self.scale
        self.limit = max(2.2 * usual, .9 * auto.size)

    def _printed(self, a, b):
        """The gap on the page if these two words take the places of neighbours."""
        if a.source is None or b.source is None or self.next.get(id(a.source)) is not b.source:
            return None
        auto = self.model.style
        gap = b.source.x0 - a.source.x1 - _bearings(
            a.source.text, b.source.text, a.source.face, b.source.face, auto, auto)
        # A speck of dirt beside a word counts as part of it and makes the gap look narrow. When
        # that word is printed anew the speck goes, so its room belongs to the gap again.
        missing = self.common - gap
        if missing > .06 * auto.size:
            for token in (a, b):
                word = token.source
                extra = word.x1 - word.x0 - _extent(word.text, word.face, auto) * self.true
                if token.kept is None and extra > .06 * auto.size:
                    return gap + min(missing, extra)
        # The thin end of a letter may be lost in the paper, which makes a gap look wide. It must not
        # stay wide when another word comes there.
        usual = self.line.get(id(a.source), self.common)
        if not shaping.shaped(a.text + b.text) and (
                a.kept is None or b.kept is None) and 0 < gap - usual < .15 * auto.size:
            return usual
        return gap

    def tab(self, a, b):
        """Where the next word starts if a wide gap, as in a table, comes before it."""
        gap = self._printed(a, b)
        return b.source.x0 if gap is not None and gap > self.limit else None

    def __call__(self, a, b):
        gap = self._printed(a, b)
        gap = self.usual if gap is None or gap > self.limit else gap * self.scale
        edge = _bearings(a.text, b.text, a.font, b.font, a.style, b.style)
        if not shaping.shaped(a.text + b.text):   # The bar over Hindi letters has a hard end
            edge -= .5 * self.inside * self.scale * (_is_drawn(a, -1) + _is_drawn(b, 0))
        return max(.08 * min(a.style.size, b.style.size), gap + edge)


def lay_out(text, quad, style, model, renderer, changes=None, holes=()):
    """Choose lines and word positions. Returns tokens and whether they overflow."""
    width, height = geo.size(quad)
    same_box = abs(width - model.width) < .5 and abs(height - model.height) < .5
    reuse = style.reuse and _default(style, model)
    space = _Spacer(model, style, catalog.get(style.font_id), renderer)
    left, right = model.insets
    room = max(1.0, width - left - right)
    lines, near = [], None
    plan = _plan(text, model, changes, holes)
    for number, row in enumerate(plan):
        tokens = []
        for item in row:
            near = _token(*item, near, model, style, renderer)
            tokens.append(near)
        if not style.wrap:
            lines.append((tokens, number, True))
            continue
        current, used = [], 0.0
        for token in tokens:
            step = token.width + (space(current[-1], token) if current else 0)
            if current and used + step > room + .5:
                lines.append((current, number, False))
                current, used, step = [], 0.0, token.width
            current.append(token)
            used += step
        lines.append((current, number, True))
    overflow = False
    wrapped = len(lines) != len(plan)
    out = []
    for i, (tokens, number, last) in enumerate(lines):
        if not tokens:
            continue
        printed = model.rows[i] if i < len(model.rows) and not wrapped and same_box else None
        gaps = [space(a, b) for a, b in zip(tokens, tokens[1:])]
        natural = sum(t.width for t in tokens) + sum(gaps)
        align, x = style.align, left
        in_place = printed and style.align == model.style.align and printed.words and reuse
        full = printed and printed.words and \
            printed.words[-1].x1 > width - right - .6 * style.size
        if in_place and [t.kept for t in tokens] == printed.words:
            for token in tokens:
                token.x, token.row = token.kept.x0, i
            out += tokens
            continue
        if printed and printed.words and align in ("left", "justify") and \
                style.align == model.style.align:
            x = printed.words[0].x0
            if tokens[0].source is printed.words[0] and not tokens[0].kept:
                # Line up the pen, not the ink: "J" and "H" leave different white space.
                old = printed.words[0]
                x += tokens[0].lead - _lead(old.text, old.face, model.style)
        if align == "justify" and len(tokens) > 1 and (not last or (
                full if printed else i < len(lines) - 1)):
            usual = sum(gaps) / len(gaps)
            extra = (width - right - x - natural) / len(gaps)
            extra = float(np.clip(extra, -.55 * usual, 1.6 * usual))
            gaps = [g + extra for g in gaps]
        elif align == "center":
            middle = (printed.words[0].x0 + printed.words[-1].x1) / 2 \
                if printed and printed.words and style.align == model.style.align else \
                left + room / 2
            x = middle - natural / 2
        elif align == "right":
            x = width - right - natural
        stay = in_place and align != "justify"
        for k, token in enumerate(tokens):
            if k and align == "left" and same_box:
                tab = space.tab(tokens[k-1], token)
                if tab is not None:            # Columns stay where they are while there is room
                    x = max(x, tab)
            if stay and align == "left" and token.kept in printed.words and \
                    abs(token.kept.x0 - x) < .04 * style.size:
                x = token.kept.x0              # Absorb tiny shifts so the word stays untouched
            token.x, token.row = x, i
            x += token.width + (gaps[k] if k < len(gaps) else 0)
        end = tokens[-1].x + tokens[-1].width
        overflow |= end > width + 1 or tokens[0].x < -1
        out += tokens
    depth = style.baseline + (len(lines) - 1) * style.line_height
    overflow |= depth > height + .05 * style.size
    return out, overflow


# Painting -----------------------------------------------------------------------------------


def _row_mask(row, words, shape):
    """Page mask of a line's ink, or only of the given words."""
    mask = np.zeros(shape[:2], np.uint8)
    line, scale = row.line, row.line.scale
    ink = line.alpha
    if (ink > .4).mean() > .5:                 # Could not isolate the ink: clear the whole box
        ink = np.ones_like(ink)
    solid = (ink > .1).astype(np.uint8)
    if row.ground is not None and row.words:   # What letters cover is known better there, see below
        top, bottom = min(w.top for w in row.words), max(w.bottom for w in row.words)
        a, b = (((v - row.y) / row.k + line.pad) * scale for v in (top, bottom))
        solid[max(0, int(a)):int(np.ceil(b)) + 1] = 1
    if words is not None:
        allow = np.zeros_like(solid)
        for word in words:
            a = ((word.x0 - row.x) / row.k + line.pad) * scale
            b = ((word.x1 - row.x) / row.k + line.pad) * scale
            allow[:, max(0, int(a) - 2):int(np.ceil(b)) + 2] = 1
        solid &= allow
    # Cover soft edges and compression halos too.
    radius = max(1.6 * scale, .045 * line.height * scale)
    size = 2 * int(np.ceil(radius)) + 1
    solid = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    placed = warp(solid.astype(np.float32), (line.pad * scale,) * 2, scale, line.quad, shape, 1,
                  sag=line.sag)
    if placed:
        part, x, y = placed
        mask[y:y+part.shape[0], x:x+part.shape[1]][part > .3] = 255
    if row.ground is not None:                 # On a picture every pixel between the strokes is kept
        hole, x, y = row.ground.hole, row.ground.x, row.ground.y
        kept = np.zeros_like(mask)
        there = slice(y, y + hole.shape[0]), slice(x, x + hole.shape[1])
        kept[there] = mask[there] * hole
        return kept
    return mask


def erase_mask(model, rows_words, shape):
    """Page mask of the ink of given words: {row index: [Printed] or None for all}."""
    mask = np.zeros(shape[:2], np.uint8)
    for i, words in rows_words.items():
        mask |= _row_mask(model.rows[i], words, shape)
    return mask


def _crumbs(image, mask, avoid, model):
    """Add to an erased area what is left of its letters: hairlines, serifs and broken bits.

    The measured ink leaves out whatever is too faint or too small to be a letter. Beside a letter
    that is gone it would stay as a speck. Larger things, such as rules, are not touched.
    """
    if not mask.any() or any(r.line.other is not None for r in model.rows):
        return mask
    ys, xs = np.nonzero(mask)
    size = model.style.size
    reach = int(np.clip(.12 * size, 3, 9))
    x0, y0 = max(0, xs.min() - 3 * reach), max(0, ys.min() - 3 * reach)
    there = slice(y0, ys.max() + 3 * reach + 1), slice(x0, xs.max() + 3 * reach + 1)
    inside, clear = _own(mask[there], avoid[there])
    clear &= ~inside
    near = (cv2.dilate(mask[there], np.ones((2 * reach + 1,) * 2, np.uint8)) > 0) & clear
    if clear.sum() < 50:
        return mask
    pixels = image[there].astype(np.float32)
    weight = clear.astype(np.float32)
    soft = lambda m: cv2.GaussianBlur(m, (0, 0), max(3.0, .3 * size))
    paper = soft(pixels * weight[..., None]) / np.maximum(soft(weight), 1e-3)[..., None]
    axis = model.ink - np.median(pixels[clear], 0)
    ink = np.where(clear, ((pixels - paper) @ axis) / max(float(axis @ axis), 400), 0).astype(np.float32)
    grain = 1.4826 * float(np.median(np.abs(ink[clear])))
    count, names, boxes, _ = cv2.connectedComponentsWithStats((ink > max(.03, 1.8 * grain)).astype(np.uint8))
    peak, beyond = np.zeros(count), np.zeros(count, bool)
    np.maximum.at(peak, names.ravel(), ink.ravel())
    beyond[np.unique(names[clear & ~near])] = True
    small = (boxes[:, 2] < .6 * size) & (boxes[:, 3] < .6 * size)
    crumbs = small & ~beyond & (peak > max(.06, 4 * grain))
    crumbs[0] = False
    if not crumbs.any():
        return mask
    out = mask.copy()
    out[there][(cv2.dilate(crumbs[names].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & clear] = 255
    return out


def background(image, model, avoid):
    """The region with all its text removed, computed once. Returns (pixels, x, y)."""
    if model.paper is None:
        jpeg = (model.press.camera if model.press is not None else presses.study(image, avoid)).jpeg
        mask = erase_mask(model, {i: None for i in range(len(model.rows))}, image.shape)
        if not model.pictured:
            mask = _halos(image, _crumbs(image, mask, avoid, model), avoid, jpeg)
        ys, xs = np.nonzero(mask)
        reach = int(max(40, 2 * model.style.size))   # Room to look for clean paper
        if HOSTED:                             # Around a huge letter this would be most of the page
            reach = min(reach, 160)
        a, b = max(0, xs.min() - reach), max(0, ys.min() - reach)
        c, d = min(image.shape[1], xs.max() + reach), min(image.shape[0], ys.max() + reach)
        there = slice(b, d), slice(a, c)
        others = {i: r.line for i, r in enumerate(model.rows) if r.line.other is not None}
        if model.pictured:
            filled = _behind(image[there], mask[there], avoid[there], model, jpeg)
        elif others:
            filled = _under(image[there], model, others, mask[there], avoid[there], (a, b))
        else:
            filled = registry.get("inpaint").fill(image[there], mask[there], avoid[there])
        model.paper = (filled, int(a), int(b))
    return model.paper


def _straight(level, hole, seen):
    """Carry the straight lines of a drawing on through a hole, up to the corners where they meet.

    Returns their strength, and all pixels that belong to them.
    """
    h, w = level.shape
    marks = ((level > .3) & seen).astype(np.uint8)
    close = cv2.dilate(hole.astype(np.uint8), np.ones((25, 25), np.uint8))
    every = np.nonzero(marks * close)          # What will be seen beside the gaps
    out, taken, lines = np.zeros((h, w), np.float32), np.zeros((h, w), bool), []
    least = max(14, h // 5)
    for _ in range(10):
        found = cv2.HoughLines(marks, 1, np.pi / 180, least)
        if found is None:
            break
        ys, xs = np.nonzero(marks)
        rho, theta = found[0, 0, :2].astype(float)
        across = np.array([np.cos(theta), np.sin(theta)])
        middle = across * rho
        for room in (2.5, 1.8, 1.8):           # Fit the line to its marks
            off = (xs - middle[0]) * across[0] + (ys - middle[1]) * across[1]
            on = np.abs(off) < room
            if on.sum() < least:
                break
            points = np.stack([xs[on], ys[on]], 1).astype(np.float64)
            middle = points.mean(0)
            along = np.linalg.eigh(np.cov((points - middle).T))[1][:, 1]
            across = np.array([-along[1], along[0]])
        off = (xs - middle[0]) * across[0] + (ys - middle[1]) * across[1]
        near = np.abs(off) < 4
        marks[ys[near], xs[near]] = 0
        if on.sum() < least or near.sum() < least:
            continue
        # The line on its own strip: columns run along it, rows across it, two to a pixel.
        t = np.arange(-(h + w), h + w + 1)
        d = np.arange(-10, 11) / 2
        core, part, bow = slice(9, 12), slice(4, 17), 0.0
        look = lambda m: cv2.remap(m.astype(np.float32), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        for turn in range(3):
            x, y = (np.float32(middle[k] + t * along[k] + d[:, None] * across[k]) for k in (0, 1))
            page = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
            known, value = (look(seen) > .95) & page, look(level)
            there = (known[core] & (value[core] > .25)).any(0)
            gone = known[core].all(0) & ~there | ~page[10]
            # Its course where it can be seen in its full width. There an arc is bent.
            mass = np.where(there & known[part].all(0), value[part].sum(0), 0)
            clear = np.flatnonzero((mass > 0) & (mass < 1.4 * np.median(mass[mass > 0]))) if mass.any() else []
            if len(clear) < 9 or turn == 2:
                break
            centre = d[part] @ value[part][:, clear] / mass[clear]
            half = max(np.ptp(clear) / 2, 1)
            bow = np.polyfit((clear - clear.mean()) / half, centre, 2)[0]
            slope, shift = np.polyfit(t[clear], centre, 1)
            middle, along = middle + shift * across, along + slope * across
            along /= np.linalg.norm(along)
            across = np.array([-along[1], along[0]])
        if there.sum() < least or abs(bow) > .9:
            continue
        full = known & there
        profile = np.array([np.median(v[k]) if k.sum() > 4 else 0 for v, k in zip(value, full)], np.float32)
        lines.append((middle, along, across, there, gone, profile))
    if lines:                                  # Pieces of arcs and letters are left to _continued()
        on = [np.abs((every[1] - m[0]) * a[0] + (every[0] - m[1]) * a[1]) < 3 for m, _, a, *_ in lines]
        if len(every[0]) and np.any(on, 0).mean() < .5:
            return out, taken
    for n, (middle, along, across, there, gone, profile) in enumerate(lines):
        t0 = -(h + w)
        run = there.copy()
        ends = np.flatnonzero(np.diff(np.concatenate([[0], (~there & ~gone).astype(np.int8), [0]])))
        for a, b in ends.reshape(-1, 2):       # Stretches that cannot be seen
            before, after = a > 0 and there[a - 1], b < len(there) and there[b]
            if before and after:
                run[a:b] = True
            elif before or after:              # As far as the line that it meets there
                for m, (other, way, *_) in enumerate(lines):
                    bend = along[0] * way[1] - along[1] * way[0]
                    if m == n or abs(bend) < .3:
                        continue
                    t = ((other - middle)[0] * way[1] - (other - middle)[1] * way[0]) / bend - t0
                    if a - 3 <= t <= b + 3:
                        run[slice(a, int(t) + 3) if before else slice(max(0, int(t) - 2), b)] = True
        ys, xs = np.nonzero(hole | seen)
        t = (xs - middle[0]) * along[0] + (ys - middle[1]) * along[1]
        d = (xs - middle[0]) * across[0] + (ys - middle[1]) * across[1]
        on = (np.abs(d) < 4) & run[np.clip(np.round(t - t0).astype(int), 0, len(run) - 1)]
        value = np.interp(d[on], np.arange(-10, 11) / 2, profile)
        ys, xs = ys[on], xs[on]
        out[ys, xs] = np.maximum(out[ys, xs], value)
        taken[ys, xs] = True
    return out * hole, taken


def _filled(crop, hole, blocked, lines, grain=True):
    """Fill gaps in a picture. The thin lines of a stamp are drawn on by themselves, over the paper."""
    if lines is None:
        return inpaint.bridged(crop, hole, blocked, grain)
    paper, ink, other = lines
    text, stamp = typo.unmix(crop.astype(np.float32) - paper, ink - paper, other)
    marks = cv2.dilate(((stamp > .15) & ~blocked).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    stamp = np.where(blocked | (stamp < .12) | (text > stamp), 0, stamp).astype(np.float32)
    clean = inpaint.bridged(crop, hole, blocked | marks, grain, 4)     # Plain paper: any way will do
    # The soft rim of a letter hides the stamp too, though it is not erased.
    rim = (cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (text > .15) & (text > .5 * stamp)
    hidden = hole | rim
    stamp[hidden] = 0
    straight, taken = _straight(stamp, hidden, ~blocked & ~rim)
    level = np.where(taken, 0, _continued(np.where(taken, 0, stamp), hidden))
    level = np.maximum(level, straight)
    level = np.where(hidden, cv2.morphologyEx(level, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), level)   # No pinholes
    level = cv2.GaussianBlur(level, (0, 0), .4)
    level -= typo.unmix(clean - paper, ink - paper, other)[1] * hole      # Where it was not all paper
    clean[hole] += (level[..., None] * other)[hole]
    return clean


def _behind(crop, mask, avoid, model, jpeg):
    """The picture behind erased letters. Only what their strokes covered is made up."""
    hole, clear = _own(mask, avoid)
    ground = next(r.ground for r in model.rows if r.ground is not None)
    filled = _filled(crop, hole, hole | ~clear, ground.lines)
    tint = ground.ink - ground.paper
    tint = tint - tint @ LUMA
    if jpeg and jpeg.halved and tint @ tint > 400:
        # Compression spreads the colour of the letters further than their light and dark.
        wide = cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        wide &= hole | clear
        far = _filled(crop, wide, wide | ~clear, ground.lines, False)
        ys, xs = np.nonzero(wide)
        more = (cv2.GaussianBlur(filled, (0, 0), .8)[ys, xs] - far[ys, xs]) @ tint / (tint @ tint)
        filled[ys, xs] -= np.clip(more, 0, .5)[:, None] * tint
    return np.clip(np.round(filled), 0, 255).astype(np.uint8)


def _continued(level, hidden):
    """Fill the hidden pixels of a drawing by running its strokes on across them.

    Each stroke keeps its direction: a pixel takes what is seen along that direction before and
    behind the gap, more from the nearer side.
    """
    ys, xs = np.nonzero(hidden)
    if not len(ys) or not level.any():
        return level
    seen = (~hidden).astype(np.float32)
    thick = float(cv2.distanceTransform(hidden.astype(np.uint8), cv2.DIST_L2, 3).max())
    soft = cv2.GaussianBlur(level * seen, (0, 0), 1.5) / (cv2.GaussianBlur(seen, (0, 0), 1.5) + .02)
    gx, gy = (cv2.Sobel(soft, cv2.CV_32F, a, b) * cv2.erode(seen, np.ones((3, 3))) for a, b in ((1, 0), (0, 1)))
    wide = lambda m: cv2.GaussianBlur(m, (0, 0), thick + 2)[ys, xs]
    xx, yy, xy = wide(gx * gx), wide(gy * gy), wide(gx * gy)
    along = .5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
    reach = int(6 * thick + 8)
    out = level.copy()
    sure, value = np.full(len(ys), 1e-9, np.float32), np.zeros(len(ys), np.float32)
    for turn in np.radians((0, -12, 12, -24, 24)):
        sides = []
        for way in (1, -1):
            dx, dy = way * np.cos(along + turn), way * np.sin(along + turn)
            far, found = np.full(len(ys), 1e3, np.float32), np.zeros(len(ys), np.float32)
            open_ = np.arange(len(ys))
            for t in range(1, reach + 1):
                x, y = (np.float32(p[open_] + t * d[open_])[None] for p, d in ((xs, dx), (ys, dy)))
                take = lambda m: cv2.remap(m, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
                clear = take(seen) > .95
                far[open_[clear]], found[open_[clear]] = t, take(level)[clear]
                open_ = open_[~clear]
                if not len(open_):
                    break
            sides.append((far, found))
        (d1, v1), (d2, v2) = sides
        # A stroke looks the same on both sides, and the straight way across is the likely one.
        cost = np.abs(v1 - v2) * 40 + (d1 + d2) + 10 * abs(turn)
        weight = np.exp(-cost / 3)
        sure, value = sure + weight, value + weight * (v1 * d2 + v2 * d1) / (d1 + d2)
    # Averages are paler than the stroke in its middle and too strong beside it.
    full = float(np.percentile(level[level > .3 * level.max()], 70))
    out[ys, xs] = np.clip((value / sure / full - .5) * 1.5 + .5, 0, 1) * full
    n, label, stats, _ = cv2.connectedComponentsWithStats((out > .05).astype(np.uint8), connectivity=8)
    out[(stats[:, 4] < 6)[label]] = 0
    return out


def _under(crop, model, lines, mask, avoid, corner):
    """Remove text but leave a stamp that crosses it: clean paper first, then the stamp again."""
    line = next(iter(lines.values()))
    pixels = crop.astype(np.float32)
    paper = np.median(pixels[(mask == 0) & (avoid == 0)], 0) if ((mask == 0) & (avoid == 0)).any() else line.paper
    text, stamp = typo.unmix(pixels - paper, line.ink - paper, line.other)
    marks = cv2.dilate((stamp > .2).astype(np.uint8), np.ones((5, 5), np.uint8))
    marks[(mask == 0) & (avoid > 0)] = 0       # Print of other lines stays as it is
    clean = registry.get("inpaint").fill(crop, mask, np.maximum(avoid, marks * 255))
    # Black letters hide the stamp below them. Its strokes are continued across the gap.
    # Compression washes the colour out of thin strokes, but only text is darker than the stamp.
    dark = (paper - pixels) @ LUMA
    full, own = (paper - line.ink) @ LUMA, -line.other @ LUMA
    if full > 1.25 * own > 0:
        core = cv2.dilate((dark > (own + full) / 2).astype(np.uint8), np.ones((5, 5), np.uint8))
        washed = (core == 0) & (marks > 0)
        stamp = np.where(washed, np.clip(dark / own, 0, 1.1), stamp)
        text = np.where(washed, 0, text)
    hidden = (text > .15) & (mask > 0)
    stamp = _continued(np.where((stamp > .12) & ~hidden, stamp, 0).astype(np.float32), hidden)
    again = clean.astype(np.float32) + cv2.GaussianBlur(stamp, (0, 0), .4)[..., None] * line.other
    return np.where(mask[..., None] > 0, np.clip(np.round(again), 0, 255), crop).astype(np.uint8)


def page_ink(shape, rows):
    """Mask of all printed ink on a page, which texture must never be copied from."""
    mask = np.zeros(shape[:2], np.uint8)
    for row in rows:
        mask |= _row_mask(row, None, shape)
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


def _upright(quad, sag):
    """True when region pixels and page pixels differ only by a shift."""
    return not sag and np.abs(quad - quad[0] - geo.rect(*geo.size(quad))).max() < .35


def _rest(crop, alpha, ink, light=0.0, usual_paper=None):
    """What is left of printed letters after paper and flat ink: grain, blotches, halos, colour bleed.

    With `light`, the light of this place is taken out of the ink. A whole word keeps what else makes
    it darker or paler than others, for which `usual_paper` is needed; single letters are evened out.
    """
    crop = crop.astype(np.float32)
    clear = (cv2.dilate((alpha > .3).astype(np.uint8), np.ones((17, 17), np.uint8)) == 0).astype(np.float32)
    if clear.mean() < .03:
        clear = np.maximum(clear, (alpha < .05).astype(np.float32))
    sigma = max(4.0, .35 * crop.shape[0])
    weight = wide_blur(clear, sigma) + 1e-4
    usual = np.median(crop[clear > 0], 0) if clear.any() else crop.reshape(-1, 3).max(0)
    paper = (wide_blur(crop * clear[..., None], sigma) + 1e-4 * usual) / weight[..., None]
    if light and usual_paper is not None:
        lit = np.clip(((paper @ LUMA + 4) / (usual_paper @ LUMA + 4)) ** light, .25, 2.5)
        return crop - paper * (1 - alpha[..., None]) - ink * (lit * alpha)[..., None]
    rest = crop - paper * (1 - alpha[..., None]) - ink * alpha[..., None]
    if light:                                  # The light here is not the light where it will go
        wide = lambda m: wide_blur(m, sigma)
        rest -= wide(rest * alpha[..., None]) / (wide(alpha) + .01)[..., None] * alpha[..., None]
    return rest


def _within(rest, own, others=None):
    """Keep `rest` close to a letter. The fourth channel says how much of the page it replaces."""
    size = 2 * int(2.4 * SPRITE) + 1
    near = cv2.dilate(own.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    if others is not None:
        near[cv2.dilate(others.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
    soft = cv2.GaussianBlur(near.astype(np.float32), (0, 0), .5 * SPRITE, borderType=cv2.BORDER_CONSTANT)
    return np.dstack([rest * soft[..., None], soft]).astype(np.float32)


def _sprite(image, model, word, usual=None):
    pad = 2
    line = model.rows[word.row].line
    crop = _cut(image, model.quad, word, pad, SPRITE, model.sag)
    alpha, _, _ = typo.separate(crop, line.ink, line.other)
    solid = alpha > .35
    if model.press is not None and model.press.rough:   # Streaks of wood can be as light as the paint
        solid &= typo.clean(alpha, pad * SPRITE, alpha.shape[0] - 2 * pad * SPRITE)[1]
    rest = _within(_rest(crop, alpha, _rgb(model.style.color), model.light, usual) * (line.other is None), solid)
    # Keep faint paper texture around the word out of the sprite.
    size = int(2 * SPRITE) | 1
    near = cv2.dilate(solid.astype(np.uint8), np.ones((size, size), np.uint8)) > 0
    return np.where(near, alpha, 0).astype(np.float32), rest, pad


def _paste(canvas, alpha, x, y, origin):
    """Add a sprite whose corner is at region position (x, y), with subpixel placement."""
    px, py = x * SPRITE + origin[0], y * SPRITE + origin[1]
    ix, iy = int(np.floor(px)), int(np.floor(py))
    h, w = alpha.shape[:2]
    moved = cv2.warpAffine(alpha, np.float32([[1, 0, px - ix], [0, 1, py - iy]]), (w + 1, h + 1),
                           flags=cv2.INTER_CUBIC)
    x0, y0 = max(0, ix), max(0, iy)
    x1, y1 = min(canvas.shape[1], ix + w + 1), min(canvas.shape[0], iy + h + 1)
    if x1 > x0 and y1 > y0:
        view, moved = canvas[y0:y1, x0:x1], moved[y0-iy:y1-iy, x0-ix:x1-ix]
        if view.ndim == 3:                     # Where two letters meet, the closer one decides
            nearer = moved[..., 3] > view[..., 3]
            view[nearer] = moved[nearer]
        else:
            np.maximum(view, moved, out=view)


def paint(image, model, text, quad, style, avoid, onto=None, changes=None, holes=()):
    """Render one edit over `onto` (the original by default). Measurements use the original.

    With `changes`, {word index: Change}, single words of a line are replaced and the words
    after them move along. `holes` are words of the line that are drawn separately.
    """
    onto = image if onto is None else onto
    renderer = registry.get("render")
    quad = geo.as_quad(quad)
    if style.fit == "shrink":
        style = _shrink(text, quad, style, model, renderer)
    tokens, overflow = lay_out(text, quad, style, model, renderer, changes, holes)
    for token in tokens:
        if token.kept is None:
            _supported(token)
    still = np.allclose(quad, model.quad, atol=.02)
    baseline = lambda t: model.rows[t.row].baseline if (
        t.row < len(model.rows) and _default(style, model) and
        abs(style.baseline - model.style.baseline) < .02 and
        abs(style.line_height - model.style.line_height) < .02 and
        abs(geo.size(quad)[1] - model.height) < .5) \
        else style.baseline + t.row * style.line_height
    level = lambda t: baseline(t) + t.rise

    # Words that keep their place keep their exact pixels.
    fixed = {id(t.kept) for t in tokens if t.hidden or t.kept and still and t.row == t.kept.row and
             abs(t.x - t.kept.x0) < .02 and
             abs(baseline(t) - model.rows[t.row].baseline) < .02}
    erase = {}
    for i, row in enumerate(model.rows):
        gone = [w for w in row.words if id(w) not in fixed]
        if len(gone) == len(row.words):
            erase[i] = None
        elif gone:
            erase[i] = gone
    mask = erase_mask(model, erase, image.shape)

    if texture := any(t.style.texture for t in tokens):
        press = printing(image, model, avoid)
        if not model.pictured:
            mask = _halos(image, _crumbs(image, mask, avoid, model), avoid, press.camera.jpeg)
    # Screenshots and faxes have the same pixels in every copy of a letter. Moving by whole pixels
    # keeps them, and keeps the grain of a word that only moves along.
    upright = _upright(quad, model.sag) and still
    exact = texture and press.exact
    whole = lambda at, phase: at + (phase - quad[0] - at + .5) % 1 - .5

    flat = _on_paper(image, model.rows)
    fresh, sprites, reused, total = {}, {}, 0, 0
    for t in tokens:
        if t.hidden:
            continue
        total += len(t.text)
        look = (t.style.color, t.style.texture)
        new = fresh.setdefault((look, t.font.id, t.style.size, t.style.letter_spacing,
                                t.style.stretch), (t, []))[1]
        old = sprites.setdefault(look, [])
        if t.kept is not None:
            reused += len(t.text)
            if id(t.kept) in fixed:
                continue
            alpha, rest, pad = _sprite(flat, model, t.kept,
                                       _usual_paper(model, avoid, image) if t.style.texture else None)
            x, y = t.x, level(t) + t.kept.top - model.rows[t.kept.row].baseline
            if upright:
                x = t.kept.x0 + round(x - t.kept.x0)
                y = t.kept.top + round(y - t.kept.top) if exact else y
            old.append((alpha, x - pad, y - pad, rest))
        elif t.glyphs is not None:
            for glyph, x in t.glyphs:
                if isinstance(glyph, str):
                    new.append(Placed(glyph, t.x - t.lead + x, level(t)))
                else:
                    reused += 1
                    at = np.array([t.x - t.lead + x + glyph.left, level(t) + glyph.top])
                    if exact and upright and glyph.phase:
                        at = whole(at, glyph.phase)
                    old.append((glyph.alpha if exact else glyph.even(), *at, glyph.rest))
        else:
            new.append(Placed(t.text, t.x - t.lead, level(t)))

    sag = model.sag * geo.size(quad)[1] / model.height
    inks, rests = {}, {}                       # (colour, texture, drawn from a font): layers
    for (look, *_), (t, placed) in fresh.items():
        finish = replace(model.finish, press=press) if t.style.texture else Finish(.35, 0, 1)
        inks.setdefault((*look, True), []).append(
            renderer.draw(placed, quad, t.style, t.font, finish, image.shape, sag))
    for look, parts in sprites.items():
        if not parts:
            continue
        x0, y0 = min(s[1] for s in parts) - 2, min(s[2] for s in parts) - 2
        x1 = max(s[1] + s[0].shape[1] / SPRITE for s in parts) + 2
        y1 = max(s[2] + s[0].shape[0] / SPRITE for s in parts) + 2
        origin = (-x0 * SPRITE, -y0 * SPRITE)
        canvas = np.zeros((int((y1 - y0) * SPRITE) + 1, int((x1 - x0) * SPRITE) + 1), np.float32)
        for alpha, x, y, _ in parts:
            _paste(canvas, alpha, x, y, origin)
        inks.setdefault((*look, False), []).append(
            warp(canvas, origin, SPRITE, quad, image.shape, 1, cv2.INTER_CUBIC, sag))
        if look[1]:
            canvas = np.zeros((*canvas.shape, 4), np.float32)
            for _, x, y, rest in parts:
                _paste(canvas, rest, x, y, origin)
            rests[look] = warp(canvas, origin, SPRITE, quad, image.shape, 1, cv2.INTER_CUBIC, sag,
                               (-255, 255))
    inks = {look: [l for l in layers if l is not None] for look, layers in inks.items()}
    layers = [l for group in inks.values() for l in group]
    if overflow and not style.wrap:
        # Running past the box only matters when it meets other print or the page edge.
        overflow = _collides(layers, avoid, model, tokens, quad, image.shape)

    boxes = [(x, y, x + a.shape[1], y + a.shape[0]) for a, x, y in layers]
    ys, xs = np.nonzero(mask)
    if len(ys):
        boxes.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    if not boxes:
        return None
    x0, y0 = int(min(b[0] for b in boxes)), int(min(b[1] for b in boxes))
    x1, y1 = int(max(b[2] for b in boxes)), int(max(b[3] for b in boxes))
    jpeg = press.camera.jpeg if texture else None
    if jpeg:                                   # Whole blocks of the compression grid
        x0, y0 = (max(0, v - (v - o) % 8) for v, o in ((x0, jpeg.x), (y0, jpeg.y)))
        x1, y1 = (min(n, v + (o - v) % 8) for v, o, n in ((x1, jpeg.x, image.shape[1]),
                                                          (y1, jpeg.y, image.shape[0])))
    before = onto[y0:y1, x0:x1]
    patch = before.copy()
    inside = mask[y0:y1, x0:x1] > 0
    if len(ys):
        paper, px, py = background(image, model, avoid)
        rows, cols = np.nonzero(inside)
        patch[rows, cols] = paper[rows + y0 - py, cols + x0 - px]
    paper, patch = patch, patch.astype(np.float32)
    touched = inside & texture
    new = np.zeros(inside.shape, bool)         # Drawn from a font, so without the page's roughness
    for (color, texture, drawn), group in sorted(inks.items(), key=lambda i: i[0][2]):
        if not group:
            continue
        ink = np.zeros(patch.shape[:2], np.float32)
        for alpha, x, y in group:
            view = ink[y-y0:y-y0+alpha.shape[0], x-x0:x-x0+alpha.shape[1]]
            stronger = np.abs(alpha) > np.abs(view)
            view[stronger] = alpha[stronger]
        if texture and not press.halo:         # Resampling rings: only a sharpened page may do that
            ink = np.clip(ink, 0, 1 if press.exact else None)
        colour = _rgb(color)
        if not texture:
            patch = np.where(ink[..., None] > .004,
                             np.round(patch * (1 - ink[..., None]) + colour * ink[..., None]), patch)
            continue
        if color == model.style.color:
            usual = _usual_paper(model, avoid, image)
            if drawn:
                colour = usual * (1 - press.strength) + press.colour * press.strength
            elif jpeg and jpeg.halved:
                colour = press.colour
        shade = _shade(paper, model, _usual_paper(model, avoid, image))
        rest = None
        if not drawn and rests.get((color, texture)):
            layer, x, y = rests[color, texture]
            rest = np.zeros((*ink.shape, 4), np.float32)
            rest[y-y0:y-y0+layer.shape[0], x-x0:x-x0+layer.shape[1]] = layer
        if drawn:
            ink = press.worn(ink, (x0, y0))
            new |= cv2.dilate(ink, np.ones((3, 3), np.uint8)) > .02
            if press.cells:
                ink = presses.enlarge(ink, press.cells, press.ragged, x0, y0)
                new |= ink > .02
        if drawn and (press.smear is not None or press.cells):
            colour = press.tones[0]
        patch = _lay(patch, ink, colour, press, (x0, y0), shade, rest)
        touched |= np.abs(ink) > .01
        if rest is not None:
            touched |= rest[..., 3] > .02
    if touched.any():
        other = (avoid[y0:y1, x0:x1] > 0) & ~inside & ~touched
        patch = _finish(before, patch, touched, other, press, x0, y0, new)
    if texture and press.exact and touched.any():   # Resampled letters must not outshine a clean page
        own = image[y0:y0+patch.shape[0], x0:x0+patch.shape[1]].reshape(-1, 3).astype(np.float32)
        own = np.vstack([own, _rgb(style.color), press.colour])
        patch = np.where(touched[..., None], np.clip(patch, own.min(0), own.max(0)), patch)
    patch = np.clip(np.round(patch), 0, 255).astype(np.uint8)
    return Painted(patch, x0, y0, bool(overflow), reused / total if total else 1.0)


LUMA = presses.LUMA


def _shade(paper, model, usual):
    """New ink sits in the same light and shadow as the paper around it."""
    ground = next((r.ground for r in model.rows if r.ground is not None), None)
    if ground is not None:
        soft = cv2.GaussianBlur(paper, (0, 0), 1).astype(np.float32)
        return np.clip((soft + 4) / (ground.paper + 4), .05, 2.5) ** ground.through
    if not model.light:
        return None
    soft = cv2.GaussianBlur(paper, (0, 0), max(2, .3 * model.style.size)).astype(np.float32)
    return np.clip(((soft @ LUMA + 4) / (usual @ LUMA + 4)) ** model.light, .25, 2.5)[..., None]


def _lay(patch, ink, colour, press, seed, shade=None, rest=None):
    """Put ink on paper. `rest` brings back what printed letters had besides flat colour."""
    alpha = ink[..., None]
    colour = np.broadcast_to(np.float32(colour), patch.shape)
    if shade is not None:
        colour = colour * shade
    axis = patch.reshape(-1, 3).mean(0) - colour.reshape(-1, 3).mean(0)
    vary = press.vary(patch, axis, seed, 1 if rest is None else TOP_UP)
    if rest is not None:                       # Printed letters come with the paper right beside them
        if press.camera.jpeg and press.camera.jpeg.halved:   # Colour is washed out again below
            rest = np.dstack([np.repeat((rest[..., :3] @ LUMA)[..., None], 3, 2), rest[..., 3]])
        near = np.clip(rest[..., 3:], 0, 1)
        if press.rough:                        # but wood grain would not continue into it
            part = np.minimum(1, 1.5 * np.clip(alpha, 0, 1))
            rest, near = rest * part, near * part
        soft = cv2.GaussianBlur(patch, (0, 0), 2)
        grain = patch - soft                   # Lines and edges of the ground are no grain
        most = 4.5 * np.median(np.abs(grain)) + 1
        patch = patch - np.clip(grain, -most, most) * (1 - np.sqrt(1 - near ** 2))
    out = patch * (1 - alpha) + (colour + vary) * alpha
    return out if rest is None else out + rest[..., :3]


TOP_UP = .45                                   # Share of the grain that moving letters smooths away


def _blocks(mask, x, y, jpeg, n=8):
    """Grow a mask to whole blocks of the compression grid. Its corner is at page position (x, y)."""
    top, left = (y - jpeg.y) % n, (x - jpeg.x) % n
    h, w = mask.shape
    full = np.pad(mask, ((top, -(top + h) % n), (left, -(left + w) % n)))
    full = full.reshape(full.shape[0] // n, n, -1, n).any((1, 3)).repeat(n, 0).repeat(n, 1)
    return full[top:top+h, left:left+w]


def _finish(before, patch, touched, other, press, x, y, new=True):
    """The last steps of the page's making: two tones, or compression."""
    if press.tones and (not press.cells or press.cells[4:6] == ("nearest", 0)):
        dark, light = press.tones
        level = ((patch - dark) @ (light - dark)) / ((light - dark) @ (light - dark))
        rng = np.random.default_rng((x, y))
        rough = cv2.GaussianBlur(rng.normal(size=level.shape).astype(np.float32), (0, 0), .8)
        if press.smear is not None:            # Only new ink needs it: the rest comes from the page
            level = 1 - presses.copy(1 - level, press.ragged, press.smear, (x, y))[..., None]
            return np.where((touched & new)[..., None], dark * (1 - level) + light * level, patch)
        if not press.cells:
            level = level + rough / max(rough.std(), 1e-6) * press.ragged * new * presses.edges(1 - level)
        return np.where(touched[..., None], np.where(level[..., None] > .5, light, dark), patch)
    if press.camera.jpeg:
        made = press.camera.jpeg.apply(patch, x, y)
        blocks = _blocks(touched, x, y, press.camera.jpeg) & ~other
        if press.camera.noise is None:         # Flat paper comes out as flat as it went in
            busy = np.abs(patch - cv2.blur(patch, (3, 3))).max(2) > .3
            blocks &= _blocks(busy, x, y, press.camera.jpeg, 16 if press.camera.jpeg.halved else 8)
        return np.where(blocks[..., None], made, patch)
    return patch


def _own(mask, avoid):
    """What is erased, and where there is no other print. `avoid` is drawn a little wider than the
    mask, so the rim that it adds around erased letters is not other print."""
    return mask > 0, (avoid == 0) | (cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0)


def _halos(image, mask, avoid, jpeg):
    """Grow an erased area over the marks that compression left around the old letters."""
    if not mask.any():
        return mask
    flat = _stains(image, mask, avoid, jpeg)
    if flat is not None or not jpeg:
        return mask if flat is None else flat
    ys, xs = np.nonzero(mask)
    x0, y0 = max(0, xs.min() - 8), max(0, ys.min() - 8)
    there = slice(y0, ys.max() + 9), slice(x0, xs.max() + 9)
    inside, clear = _own(mask[there], avoid[there])
    ring = _blocks(inside, x0, y0, jpeg) & ~inside & clear
    luma = image[there].astype(np.float32) @ LUMA
    rough = np.abs(luma - cv2.GaussianBlur(luma, (0, 0), 1.2))
    calm = clear & ~inside & ~ring
    usual = np.median(rough[calm]) if calm.sum() > 50 else 0.0
    # Only where the marks can be seen; good paper is better left alone.
    marks = cv2.dilate((ring & (rough > 3 * usual + 1.5)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out = mask.copy()
    out[there][marks & ring] = 255
    return out


def _stains(image, mask, avoid, jpeg):
    """The erased area plus whole blocks of the compression, on paper of one flat colour.

    There even the faintest marks show, and nothing is lost by clearing all of them. Returns None
    for any other page. Without `jpeg` the page may still be a compressed one whose tables could
    not be told: its marks give it away.
    """
    ys, xs = np.nonzero(mask)
    x0, y0 = max(0, xs.min() - 64), max(0, ys.min() - 64)
    there = slice(y0, ys.max() + 65), slice(x0, xs.max() + 65)
    inside, clear = _own(mask[there], avoid[there])
    grid = jpeg or Jpeg(75, True)
    cell = 16 if grid.halved else 8
    pixels = image[there].astype(np.float32)
    calm = ~_blocks(inside | ~clear, x0, y0, grid, cell)
    if calm.sum() < 200:
        return None
    paper = np.median(pixels[calm][::1 + int(calm.sum()) // 20000], 0)
    away = np.abs(pixels - paper).max(2)
    if (away[calm] < 1.5).mean() < .9:
        return None
    ring = _blocks(inside, x0, y0, grid, cell)
    if grid.halved:                            # Enlarged colour runs one pixel into the next block
        ring = cv2.dilate(ring.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ring &= ~inside & clear
    contrast = float(np.percentile(away[inside], 90))
    if jpeg is None:                           # A clean page has nothing faint beside its letters
        faint = (away > .5) & (away < .25 * contrast)
        if faint[ring].mean() < max(.04, 4 * faint[calm].mean()):
            return None
    # Rules, icons and other things that belong to the page keep the marks around them.
    own = _blocks(clear & ~inside & (away > max(.3 * contrast, 12)), x0, y0, grid)
    out = mask.copy()
    out[there][ring & ~own] = 255
    return out


def printing(image, model, avoid):
    """Print the region's own words again and adjust the press until they look like the page."""
    if model.press is not None:
        return model.press
    camera = presses.study(image, avoid)
    # Other lines of the page in the same type and colours were printed the same way.
    face = model.rows[0].words[0].face.id if model.rows and model.rows[0].words else None
    look = np.float32([*_rgb(model.style.color), *_usual_paper(model, avoid, image),    # Less than 5 apart is alike
                       200 * np.log(max(model.style.size, 1)), 30 * model.finish.blur, 60 * model.finish.gain])
    alike = not model.pictured and face is not None
    if alike:
        for page, font, other, press in presses.known:
            if page is camera and font == face and np.abs(other - look).max() < 5:
                model.press = replace(press)
                return model.press
    press = _measured_press(image, model, avoid, camera)
    if alike and not press.cells:
        presses.known.append((camera, face, look, replace(press)))
        del presses.known[:-24]
    return press


def _measured_press(image, model, avoid, camera):
    press = model.press = presses.Press(camera=camera)
    if model.pictured:                         # Measured as if it stood on plain paper
        rows = [replace(r, ground=None) for r in model.rows]
        plain = replace(model, rows=rows, paper=None, press=press, collect=None)
        return _adjust(_on_paper(image, model.rows), plain, avoid, press)
    return _adjust(image, model, avoid, press)


def _adjust(image, model, avoid, press):
    old = model.finish.blur ** 2
    press.blur, press.gain = (old, 0.0, old), model.finish.gain
    page, px, py = background(image, model, avoid)
    words = sorted((w for r in model.rows for w in r.words), key=lambda w: -len(w.text))[:8]
    style, renderer, plain = model.style, registry.get("render"), Finish(0, 0, 1)
    ink, usual = _rgb(style.color), _usual_paper(model, avoid, image)
    press.colour = ink
    axis = usual - ink
    size = float(axis @ axis)
    if size < 400:
        return press
    whole = geo.bbox(model.quad, image.shape, 2)
    view = image[whole[1]:whole[3], whole[0]:whole[2]]
    press.tones = presses.two_tones(view)
    copied, specks = presses.photocopy(view) if not press.tones and not press.camera.jpeg else (False, False)
    noise, pair = press.camera.noise, None
    if noise is None and (pair := presses.tones(view)) and (pair[1] - pair[0]) @ LUMA > 70:
        if not press.tones and not press.camera.jpeg and not copied:   # The same in grey and light grey
            way = (pair[0] - pair[1]) / ((pair[0] - pair[1]) @ (pair[0] - pair[1]))
            copied = presses.smoothed(np.clip((view - pair[1]) @ way, 0, 1.2).astype(np.float32))
        press.cells = presses.enlarged(image, whole, *pair)
        copied = copied and not press.cells
    trials, total = [], np.zeros(3)
    for word in words:
        row = model.rows[word.row]
        placed = [Placed(word.text, word.x0 - _lead(word.text, word.face, style), row.baseline)]
        drawn = renderer.draw(placed, model.quad, style, word.face, plain, image.shape, model.sag)
        if drawn is None:
            continue
        reach = int(np.ceil(3 * model.finish.blur + 6))
        x0, y0 = max(px, drawn[1] - reach), max(py, drawn[2] - reach)
        x1 = min(px + page.shape[1], drawn[1] + drawn[0].shape[1] + reach)
        y1 = min(py + page.shape[0], drawn[2] + drawn[0].shape[0] + reach)
        sharp = np.zeros((y1 - y0, x1 - x0), np.float32)
        a, b = max(0, y0 - drawn[2]), max(0, x0 - drawn[1])
        part = drawn[0][a:a + sharp.shape[0], b:b + sharp.shape[1]]
        v, u = max(0, drawn[2] - y0), max(0, drawn[1] - x0)
        part = part[:sharp.shape[0] - v, :sharp.shape[1] - u]
        sharp[v:v+part.shape[0], u:u+part.shape[1]] = part
        own = _row_mask(row, [word], image.shape)[y0:y1, x0:x1] > 0
        paper = page[y0-py:y1-py, x0-px:x1-px].astype(np.float32)
        seen = image[y0:y1, x0:x1].astype(np.float32)
        soft, shade = cv2.GaussianBlur(paper, (0, 0), 3), _shade(paper, model, usual)
        way = soft - ink * (1 if shade is None else shade)
        way = way / np.maximum((way ** 2).sum(2), .1 * size)[..., None]     # From this ink to this paper
        dark = np.where(own, ((soft - seen) * way).sum(2), 0).astype(np.float32)
        clear = own | (avoid[y0:y1, x0:x1] == 0)
        total = total + (soft - seen)[clear].sum(0)
        trials.append((dark, sharp, seen, paper, own, x0, y0, soft, way, shade))
    if not trials or max(t[1].max() for t in trials) < .1:
        return press
    thick = max(1.0, _stroke(model.rows[0].line) * model.rows[0].k)
    if press.cells:
        dark, light = press.tones = pair
        way, step = (dark - light) / ((dark - light) @ (dark - light)), np.sqrt(press.cells[0] * press.cells[2])
        sx, ox, sy, oy = press.cells[:4]
        printed = [presses._cells(np.where(t[4], (t[2] - light) @ way, 0), sx, sy, ox, oy, t[5], t[6]) for t in trials]
        blur, gain, press.ragged = presses.ragged(
            printed, [presses.shrink(t[1], press.cells, t[5], t[6]) for t in trials],
            max(1.0, thick / step), (0, .3, .5, .8), (.8, .9, 1.0, 1.1, 1.25, 1.4, 1.6))
        press.blur, press.halo = ((blur * sx) ** 2, 0.0, (blur * sy) ** 2), 0.0
        goal = sum(float(p.sum()) for p in printed)

        def missing(gain):
            press.gain = gain
            return abs(goal - sum(presses.coarse(press.shape(t[1]), press.cells, press.ragged, t[5], t[6]).sum()
                                  for t in trials))
        press.gain = float(min(gain * np.arange(.8, 1.41, .05), key=missing))
        return press
    grain = float(np.interp(usual @ LUMA, noise.level, noise.strength)) / np.sqrt(size) if noise else 0.0
    if not press.tones:
        found = presses.fit_optics([t[:2] for t in trials], grain, noise.spectrum if noise else None)
        if found:
            press.blur, press.halo, press.reach = found
        if press.halo:                         # Only as much as can be seen beside the letters
            seen_ = presses.overshoot([np.where(t[4], t[0], 0) for t in trials])
            made_ = presses.overshoot([press.shape(t[1]) for t in trials])
            press.halo *= float(np.clip(seen_ / max(made_, 1e-4), 0, 1))
            if press.halo < .12:
                found = presses.fit_optics([t[:2] for t in trials], grain, noise.spectrum if noise else None, (0,))
                press.blur, press.halo = found[0] if found else press.blur, 0.0
    press.gain = 1.0
    if not press.camera.noise and max(press.blur) < .12 and not press.tones and not copied:
        press.halo = 0.0                       # A screenshot: nothing was lost and nothing added
    elif not copied:
        press.wear = presses.wear([(t[0], press.shape(t[1])) for t in trials],
                                  float(np.sqrt((press.blur[0] + press.blur[2]) / 2)))

    def photocopied(always=False):
        """Fit a page driven to black and white. False if its letters are as smooth as drawn ones."""
        dark, light = press.tones or pair or (np.zeros(3, np.float32), np.full(3, 255, np.float32))
        printed = [((((t[2] - light) @ (dark - light)) > .5 * ((dark - light) @ (dark - light))) & t[4])
                   .astype(np.float32) for t in trials]
        blur, gain, rough = presses.ragged(printed, [press.worn(t[1], (t[5], t[6])) for t in trials], thick)
        if not press.tones and not specks and rough < .1 and not always:
            return False                       # A clean black and white page has smooth outlines
        press.gain, press.ragged = gain, rough
        press.blur, press.halo = (blur ** 2, 0.0, blur ** 2), 0.0
        if copied:
            press.tones, press.ragged = (dark, light), rough if always else max(rough, .1)
            greys = lambda m: ((m > .15) & (m < .85)).sum() / max((m > .15).sum(), 1)
            level = lambda m: ((m - light) @ (dark - light)) / ((dark - light) @ (dark - light))
            goal = greys(np.concatenate([level(t[2][t[4]]) for t in trials]))
            press.smear = min((.4, .55, .7, .9), key=lambda s: abs(goal - greys(np.concatenate(
                [presses.copy(press.shape(t[1]), press.ragged, s, 4).ravel() for t in trials]))))
            goal = sum(level(t[2])[t[4]].sum() for t in trials)

            def lack(gain):
                press.gain = gain
                return abs(goal - sum(presses.copy(press.shape(t[1]), press.ragged, press.smear, 4).sum()
                                      for t in trials))
            press.gain = min(gain * np.arange(.8, 1.31, .05), key=lack)
        return True

    if (press.tones or copied) and photocopied():
        return press
    shape = lambda t: press.worn(press.shape(t[1]), (t[5], t[6]))    # The gaps are part of what is seen
    drawn = [shape(t) for t in trials]
    seen = np.concatenate([t[0][t[4]] for t in trials])
    made = np.concatenate([d.ravel() for d in drawn])
    mass = float(seen.sum()) / max(float(made.sum()), 1e-3)
    square = max(float((seen ** 2).sum()) - len(seen) * grain ** 2, 1e-3) / max(float((made ** 2).sum()), 1e-3)
    press.strength = float(np.clip(square / max(mass, .1), .9, 1.35))
    press.gain = float(np.clip(mass / press.strength, .88, 1.15))
    made = sum(float(shape(t).sum()) for t in trials)
    press.strength = float(np.clip(seen.sum() / max(made, 1e-3), .9, 1.35))

    def top(shapes):                           # Without most of the noise
        soft = np.concatenate([cv2.GaussianBlur(np.float32(m), (0, 0), .8).ravel() for m in shapes])
        return float(np.percentile(soft[soft > .3], 80)) if (soft > .3).any() else 1.0
    if copied and press.strength > 1.2 and not press.exact and photocopied(True):
        press.strength = 1.0                   # Thin parts were lost and thick ones grew
        return press
    if not press.exact:
        # The middle of a stroke must be as dark as in print. Equal totals alone make new letters
        # a little too dark and too thin.
        press.strength *= float(np.clip(top([t[0] for t in trials]) / max(
            top([shape(t) for t in trials]) * press.strength, 1e-3), .88, 1.03))
        made = sum(float(shape(t).sum()) for t in trials) * press.strength
        press.gain = float(np.clip(press.gain * seen.sum() / max(made, 1e-3), .88, 1.15))
    thick = _stroke(model.rows[0].line) * model.rows[0].k
    if press.camera.jpeg and total @ axis > 0 and thick < 6:    # Thick strokes show their colour
        # Halved colour bleeds out of thin strokes. All of it together still tells the ink's colour.
        tint = total * (axis @ LUMA) / max(abs(total @ LUMA), 1e-3) * np.sign(total @ LUMA)
        if abs(axis @ LUMA) > 25 and np.abs(tint - axis).max() < 70:
            press.colour = np.clip(usual - tint, 0, 255).astype(np.float32)
    if press.exact:
        press.strength = min(press.strength, 1.0)   # Nothing on a clean page is darker than its ink
        return press

    def spread(crops):
        rows = []
        for crop, trial in zip(crops, trials):
            dark = ((trial[7] - crop) * trial[8]).sum(2).astype(np.float32)
            rows.append(presses.variation(crop @ LUMA, np.where(trial[4], cv2.GaussianBlur(dark, (0, 0), .7), 0)))
        value, many = (np.stack(m) for m in zip(*rows))
        many = many * ~np.isnan(value)
        return np.where(many.any(0), (np.nan_to_num(value) * many).sum(0) / np.maximum(many.sum(0), 1), np.nan)

    def proof():
        out, colour = [], usual * (1 - press.strength) + press.colour * press.strength
        for _, sharp, seen, paper, _, x, y, _, _, shade in trials:
            shape = press.worn(press.shape(sharp), (x, y))
            laid = _lay(paper, shape, colour, press, (x, y), shade)
            made = _finish(paper, laid, np.abs(shape) > .01, np.zeros(shape.shape, bool), press, x, y)
            out.append(np.clip(np.round(made), 0, 255))
        return spread(out)
    goal, flat = spread([t[2] for t in trials]), proof()
    excess = np.maximum(goal - 1.25 * flat, 0)    # Compression alone varies that much
    if np.isnan(excess).all() or np.nanmax(goal) < .5:
        return press
    press.fine, press.coarse, press.grain = map(float, presses.split(excess, noise))
    if noise is None and max(press.fine, press.coarse) < 2:
        press.fine = press.coarse = 0.0        # A clean page: this is only the edges of the letters
        return press
    first = proof()
    more = np.sqrt(np.clip(excess / np.maximum(first - flat, .05), .3, 2.5))
    press.fine *= float(np.nan_to_num(more[0], nan=1))
    press.coarse *= float(np.nan_to_num(more[-1], nan=1))
    if noise:                                  # Thin strokes can make noise look stronger than it is
        lighter = max(1.0, np.sqrt((ink @ LUMA + 8) / (usual @ LUMA + 8)))
        press.fine = float(min(press.fine, 1.1 * grain * np.sqrt(size) * lighter))
    # Where the paper itself is rough, as wood or brick, paint shows the same roughness.
    paper = np.concatenate([t[3] @ LUMA for t in trials if t[3].shape[0] == trials[0][3].shape[0]], 1)
    rough = presses.variation(paper, np.ones(paper.shape, np.float32))[0][-1]
    own = (grain * np.sqrt(size)) ** 2
    press.rough = bool(rough > 2.5 * own + 2)
    if press.coarse and press.rough:
        press.through = float(min(1, press.coarse / np.sqrt(rough - own)))
        press.coarse = float(np.sqrt(max(0, press.coarse ** 2 - press.through ** 2 * (rough - own))))
        press.fine = float(np.sqrt(max(0, press.fine ** 2 - press.through ** 2 * own)))
    return press


def _supported(token):
    """Refuse letters the font can not draw, rather than leave boxes or gaps."""
    table = catalog.metrics[catalog.row[token.font.id]]
    if shaping.shaped(token.text):
        missing = shaping.missing(token.text, token.font)
    else:
        missing = sorted({c for c in token.text if c not in CHAR_INDEX or np.isnan(table[CHAR_INDEX[c], 0])})
    if missing:
        raise ValueError(f"{token.font.family} has no {' '.join(missing[:8])}. Choose another font.")


def _usual_paper(model, avoid, image):
    """Colour of the paper under the original text, which its ink was measured on."""
    if model.pictured:
        return np.median([r.ground.paper for r in model.rows if r.ground is not None], 0).astype(np.float32)
    paper, x, y = background(image, model, avoid)
    inside = geo.fill(paper.shape, [model.quad], (x, y)) > 0
    return np.median(paper[inside], 0).astype(np.float32) if inside.any() else np.full(3, 128, np.float32)


def _collides(layers, avoid, model, tokens, quad, shape):
    h = geo.size(quad)[1]
    right = max(t.x + t.width for t in tokens)
    ends = geo.project(geo.homography(quad), [[min(t.x for t in tokens), h / 2], [right, h / 2]])
    if (ends < 0).any() or (ends > (shape[1], shape[0])).any():
        return True
    own = geo.fill(shape, [model.quad]) > 0
    for alpha, x, y in layers:
        there = (slice(y, y + alpha.shape[0]), slice(x, x + alpha.shape[1]))
        if ((alpha > .3) & (avoid[there] > 0) & ~own[there]).sum() > 3:
            return True
    return False


def _shrink(text, quad, style, model, renderer):
    """Largest size at which the text fits its box."""
    if not lay_out(text, quad, style, model, renderer)[1]:
        return style
    low, high = .2, 1.0
    for _ in range(8):
        mid = (low + high) / 2
        trial = _scaled(style, mid)
        if lay_out(text, quad, trial, model, renderer)[1]:
            high = mid
        else:
            low = mid
    return _scaled(style, low)


def _scaled(style, k):
    return replace(style, size=style.size * k, letter_spacing=style.letter_spacing * k,
                   line_height=style.line_height * k)
