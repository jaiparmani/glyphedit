"""Apply edits to a page: erase old ink, then place kept, reused and new words."""
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher

import cv2
import numpy as np

from . import geometry as geo
from . import registry
from . import typography as typo
from .catalog import CHAR_INDEX, catalog
from .engines.render import advances, coverage, soften, warp
from .interfaces import Finish, Placed, Style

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


@dataclass
class Row:
    text: str
    words: list
    line: typo.Line                            # Measured in its own sub-quad
    x: float                                   # Offset and scale into region space
    y: float
    k: float
    baseline: float = 0.0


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
    glyphs: dict = field(default_factory=dict)
    paper: tuple | None = None                 # Text-free background, see background()
    measured: dict = field(default_factory=dict)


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
        k = (x1 - x0) / line.width
        words = [Printed(w.text, x0 + w.x0 * k, x0 + w.x1 * k, y0 + w.top * k,
                         y0 + w.bottom * k, len(rows)) for w in line.words]
        rows.append(Row(text, words, line, x0, y0, k))
    return rows


def _baseline(row, font, size):
    """Baseline that best explains where the words sit, in region pixels."""
    table = catalog.metrics[catalog.row[font.id]]
    values = []
    for word in row.words:
        known = [CHAR_INDEX[c] for c in word.text if c in CHAR_INDEX]
        if known:
            values += [word.top + size * table[known, 3].max(),
                       word.bottom + size * table[known, 4].min()]
    return float(np.median(values)) if values else row.y + row.line.height * row.k * .8


def analyse(image, region, lines):
    """Build the model for a region from its lines, given as (text, quad)."""
    catalog.ensure()
    quad = geo.as_quad(region["quad"])
    width, height = geo.size(quad)
    sag = region.get("sag", 0.0)
    rows = rows_of(image, quad, lines, sag)
    samples = [r.line for r in rows if r.words]
    if not samples:
        raise ValueError("No printed text could be measured here.")
    # Start from the richest line; it carries the most evidence about the font.
    samples.sort(key=lambda l: -len(l.text))
    matches = registry.get("fonts").rank(samples[:3], catalog.fonts, 5)
    if not matches:
        raise ValueError("No font covers the characters in this text.")
    ink = np.median([s.ink for s in samples], 0)
    k = float(np.median([r.k for r in rows]))
    styles = []
    for match in matches:
        size = match.size * k
        bases = [_baseline(r, match.font, size) for r in rows]
        gap = float(np.median(np.diff(bases))) if len(bases) > 1 else size * 1.2
        spacing = match.letter_spacing * k
        styles.append(Style(match.font.id, round(size, 2), _hex(ink),
                            round(spacing, 2) if abs(spacing) > .004 * size else 0.0,
                            round(gap, 2), round(bases[0], 2), region["align"],
                            round(match.stretch, 4)))
        match.style = styles[-1]
    font = matches[0].font
    for row in rows:
        row.baseline = _baseline(row, font, styles[0].size)
    insets = (max(0.0, min(w.x0 for r in rows for w in r.words)),
              max(0.0, width - max(w.x1 for r in rows for w in r.words)))
    model = Model(quad, width, height, rows, styles[0], matches, Finish(), insets, ink, sag)
    model.light = _lighting(image, model)
    model.finish = _calibrate(image, model, font)
    model.measured = dict(blur=round(model.finish.blur, 2), slant=round(_slant(samples[0]), 1),
                          stroke=round(_stroke(samples[0]) * k, 2),
                          line_spacing=styles[0].line_height if len(rows) > 1 else None)
    return model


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
    h, w = alpha.shape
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


def _calibrate(image, model, font):
    """Find the blur and ink gain that turn drawn words into the scanned ones."""
    style = model.style
    trials = []
    words = sorted((w for r in model.rows for w in r.words), key=lambda w: -len(w.text))[:4]
    for word in words:
        pad = 3
        sub = geo.sub_quad(model.quad, word.x0, word.top, word.x1, word.bottom, model.sag)
        seen, _, _ = typo.separate(geo.rectify(image, sub, pad), model.ink)
        k = 4
        alpha, _ = coverage([(word.text, 0)], font, style.size * k, style.letter_spacing * k,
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
    left: float                                # Ink offset from the pen, region pixels
    top: float                                 # Ink offset from the baseline (negative is up)
    width: float
    likeness: float


def harvest(image, model, neighbours):
    """Collect clean single letters printed in this style.

    `neighbours` are (rows, quad) of other lines that may share the style. Every letter is
    checked against the matched font, so misread text and other styles are left out.
    """
    font, style = model.matches[0].font, model.style
    table = catalog.metrics[catalog.row[font.id]]
    found = {}
    for rows, quad, sag in [(model.rows, model.quad, model.sag), *neighbours]:
        for row in rows:
            ratio = 1.0
            if quad is not model.quad:
                size = _size(row, table)
                if not size or abs(size / style.size - 1) > .05 or \
                        np.abs(row.line.ink - model.ink).max() > 45:
                    continue
                ratio = style.size / size
            base = _baseline(row, font, style.size / ratio)
            for word in row.words:
                if all(c in found and found[c].likeness > .95 for c in word.text):
                    continue
                for char, glyph in _letters(image, quad, word, base, font, table,
                                            style.size, ratio, row.line.ink, sag, style.stretch):
                    known = found.get(char)
                    if known is None or glyph.likeness > known.likeness:
                        found[char] = glyph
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
        ids = [CHAR_INDEX[c] for c in word.text if c in CHAR_INDEX]
        if ids:
            top += [table[ids, 3].max(), table[ids, 4].min()]
            y += [word.top, word.bottom]
    if len(y) < 2:
        return None
    m, y = np.array(top) - np.mean(top), np.array(y) - np.mean(y)
    return float(-(m * y).sum() / max(1e-9, (m ** 2).sum()))


def _letters(image, quad, word, base, font, table, size, ratio, ink, sag, stretch):
    """Split a word whose letters do not touch. Yields (character, Glyph)."""
    ids = [CHAR_INDEX.get(c) for c in word.text]
    if None in ids:
        return
    pad = 2
    alpha, _, _ = typo.separate(_cut(image, quad, word, pad, SPRITE * ratio, sag), ink)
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
        ink = np.where(near & ~others, alpha, 0).astype(np.float32)
        rows = np.flatnonzero(own.any(1))
        x0, x1 = max(0, a - 3), min(ink.shape[1], b + 3)
        y0, y1 = max(0, rows[0] - 3), min(ink.shape[0], rows[-1] + 4)
        ink = ink[y0:y1, x0:x1]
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
        p, q = (cv2.GaussianBlur(m, (0, 0), 1.8) for m in (own_ink, drawn))
        likeness = float((p * q).sum() / np.sqrt((p ** 2).sum() * (q ** 2).sum() + 1e-6))
        if likeness < .86:
            continue
        top = (word.top - base - pad) * ratio + y0 / SPRITE
        yield char, Glyph(ink, float(table[index, 1]) * size * stretch - (a - x0) / SPRITE, float(top),
                          width, likeness)


# Layout -------------------------------------------------------------------------------------


@dataclass
class Token:
    text: str
    width: float                               # From pen origin to the next word gap
    kept: Printed | None = None
    glyphs: list | None = None                 # (Glyph, x offset)
    lead: float = 0.0                          # Pen origin to ink left edge
    x: float = 0.0
    row: int = 0


def _default(style, model):
    """True while the user has not restyled the text."""
    auto = model.style
    return (style.font_id == auto.font_id and abs(style.size - auto.size) < .02 * auto.size and
            style.color.lower() == auto.color and abs(style.stretch - auto.stretch) < .005 and
            abs(style.letter_spacing - auto.letter_spacing) < .01 * auto.size)


def _build(text, kept, reuse, model, style, font, renderer):
    if kept is not None:
        return Token(text, kept.x1 - kept.x0, kept)
    if reuse:
        letters = [c for c in text if c.isalnum()]
        if letters and all(c in model.glyphs for c in letters):
            table = catalog.metrics[catalog.row[font.id]]
            pens = advances(text, font)
            x, placed = 0.0, []
            for i, char in enumerate(text):
                step = ((pens[i+1] - pens[i]) * style.size + style.letter_spacing) * style.stretch
                glyph = model.glyphs.get(char)
                if glyph:
                    placed.append((glyph, x))
                    ink = (table[CHAR_INDEX[char], 2] - table[CHAR_INDEX[char], 1]) \
                        * style.size * style.stretch
                    step += glyph.width - ink  # Follow the printed letter's own width
                else:
                    placed.append((char, x))
                x += step
            lead = _lead(text, font, style)
            return Token(text, x - style.letter_spacing - lead, None, placed, lead)
    lead = _lead(text, font, style)
    return Token(text, renderer.advance(text, style, font) - lead, None, None, lead)


def _lead(text, font, style):
    index = CHAR_INDEX.get(text[0])
    bearing = catalog.metrics[catalog.row[font.id]][index, 1] if index is not None else 0
    return float(np.nan_to_num(bearing)) * style.size * style.stretch


def _bearings(left, right, style, font):
    """White space the font leaves after one word and before the next."""
    table = catalog.metrics[catalog.row[font.id]]
    a, b = CHAR_INDEX.get(left[-1]), CHAR_INDEX.get(right[0])
    after = table[a, 0] - table[a, 2] if a is not None else 0
    before = table[b, 1] if b is not None else 0
    return float(np.nan_to_num(after) + np.nan_to_num(before)) * style.size * style.stretch


def _spacer(model, style, font, renderer):
    """Return a function giving the ink gap between two words."""
    if _default(style, model):
        seen = [b.x0 - a.x1 - _bearings(a.text, b.text, style, font)
                for r in model.rows for a, b in zip(r.words, r.words[1:])]
    else:
        seen = []
    space = float(np.median(seen)) if seen else (
        renderer.advance(" ", style, font) + 2 * style.letter_spacing * style.stretch)
    return lambda a, b: max(.08 * style.size, space + _bearings(a.text, b.text, style, font))


def lay_out(text, quad, style, model, font, renderer):
    """Choose lines and word positions. Returns tokens and whether they overflow."""
    width, height = geo.size(quad)
    same_box = abs(width - model.width) < .5 and abs(height - model.height) < .5
    reuse = style.reuse and _default(style, model)
    old = [w for r in model.rows for w in r.words]
    new_rows = [row.split() for row in text.split("\n")]
    flat = [w for row in new_rows for w in row]
    kept = {}
    if reuse:
        for block in SequenceMatcher(None, [w.text for w in old], flat, False).get_matching_blocks():
            for k in range(block.size):
                kept[block.b + k] = old[block.a + k]
    space = _spacer(model, style, font, renderer)
    left, right = model.insets
    room = max(1.0, width - left - right)
    lines, at = [], 0
    for number, row in enumerate(new_rows):
        tokens = []
        for word in row:
            tokens.append(_build(word, kept.get(at), reuse, model, style, font, renderer))
            at += 1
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
    wrapped = len(lines) != len(new_rows)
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
        for token, gap in zip(tokens, [*gaps, 0]):
            if stay and align == "left" and token.kept in printed.words and \
                    abs(token.kept.x0 - x) < .04 * style.size:
                x = token.kept.x0              # Absorb tiny shifts so the word stays untouched
            token.x, token.row = x, i
            x += token.width + gap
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
    return mask


def erase_mask(model, rows_words, shape):
    """Page mask of the ink of given words: {row index: [Printed] or None for all}."""
    mask = np.zeros(shape[:2], np.uint8)
    for i, words in rows_words.items():
        mask |= _row_mask(model.rows[i], words, shape)
    return mask


def background(image, model, avoid):
    """The region with all its text removed, computed once. Returns (pixels, x, y)."""
    if model.paper is None:
        mask = erase_mask(model, {i: None for i in range(len(model.rows))}, image.shape)
        ys, xs = np.nonzero(mask)
        reach = int(max(40, 2 * model.style.size))   # Room to look for clean paper
        a, b = max(0, xs.min() - reach), max(0, ys.min() - reach)
        c, d = min(image.shape[1], xs.max() + reach), min(image.shape[0], ys.max() + reach)
        filled = registry.get("inpaint").fill(image[b:d, a:c], mask[b:d, a:c], avoid[b:d, a:c])
        model.paper = (filled, int(a), int(b))
    return model.paper


def page_ink(shape, rows):
    """Mask of all printed ink on a page, which texture must never be copied from."""
    mask = np.zeros(shape[:2], np.uint8)
    for row in rows:
        mask |= _row_mask(row, None, shape)
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


def _sprite(image, model, word):
    pad = 2
    ink = model.rows[word.row].line.ink
    alpha, _, _ = typo.separate(_cut(image, model.quad, word, pad, SPRITE, model.sag), ink)
    # Keep faint paper texture around the word out of the sprite.
    size = int(2 * SPRITE) | 1
    near = cv2.dilate((alpha > .35).astype(np.uint8), np.ones((size, size), np.uint8)) > 0
    return np.where(near, alpha, 0).astype(np.float32), pad


def _paste(canvas, alpha, x, y, origin):
    """Add a sprite whose corner is at region position (x, y), with subpixel placement."""
    px, py = x * SPRITE + origin[0], y * SPRITE + origin[1]
    ix, iy = int(np.floor(px)), int(np.floor(py))
    h, w = alpha.shape
    moved = cv2.warpAffine(alpha, np.float32([[1, 0, px - ix], [0, 1, py - iy]]), (w + 1, h + 1),
                           flags=cv2.INTER_CUBIC)
    x0, y0 = max(0, ix), max(0, iy)
    x1, y1 = min(canvas.shape[1], ix + w + 1), min(canvas.shape[0], iy + h + 1)
    if x1 > x0 and y1 > y0:
        view = canvas[y0:y1, x0:x1]
        np.maximum(view, moved[y0-iy:y1-iy, x0-ix:x1-ix], out=view)


def paint(image, model, text, quad, style, avoid, onto=None):
    """Render one edit over `onto` (the original by default). Measurements use the original."""
    onto = image if onto is None else onto
    renderer = registry.get("render")
    quad = geo.as_quad(quad)
    font = catalog.get(style.font_id)
    unsupported = sorted({c for c in text if not c.isspace() and c in CHAR_INDEX and np.isnan(
        catalog.metrics[catalog.row[font.id]][CHAR_INDEX[c], 0])} |
        {c for c in text if not c.isspace() and c not in CHAR_INDEX})
    if unsupported:
        raise ValueError(f"{font.family} has no {' '.join(unsupported[:8])}. Choose another font.")
    if style.fit == "shrink":
        style = _shrink(text, quad, style, model, font, renderer)
    tokens, overflow = lay_out(text, quad, style, model, font, renderer)
    still = np.allclose(quad, model.quad, atol=.02)
    baseline = lambda t: model.rows[t.row].baseline if (
        t.row < len(model.rows) and _default(style, model) and
        abs(style.baseline - model.style.baseline) < .02 and
        abs(style.line_height - model.style.line_height) < .02 and
        abs(geo.size(quad)[1] - model.height) < .5) \
        else style.baseline + t.row * style.line_height

    # Words that keep their place keep their exact pixels.
    fixed = {id(t.kept) for t in tokens if t.kept and still and t.row == t.kept.row and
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

    fresh, sprites, reused, total = [], [], 0, 0
    for t in tokens:
        total += len(t.text)
        if t.kept is not None:
            reused += len(t.text)
            if id(t.kept) in fixed:
                continue
            alpha, pad = _sprite(image, model, t.kept)
            rise = t.kept.top - model.rows[t.kept.row].baseline
            sprites.append((alpha, t.x - pad, baseline(t) + rise - pad))
        elif t.glyphs is not None:
            for glyph, x in t.glyphs:
                if isinstance(glyph, str):
                    fresh.append(Placed(glyph, t.x - t.lead + x, baseline(t)))
                else:
                    reused += 1
                    sprites.append((glyph.alpha, t.x - t.lead + x + glyph.left,
                                    baseline(t) + glyph.top))
        else:
            fresh.append(Placed(t.text, t.x - t.lead, baseline(t)))

    finish = model.finish if style.texture else Finish(.35, 0, 1)
    sag = model.sag * geo.size(quad)[1] / model.height
    layers = [renderer.draw(fresh, quad, style, font, finish, image.shape, sag)]
    if sprites:
        x0, y0 = min(s[1] for s in sprites) - 2, min(s[2] for s in sprites) - 2
        x1 = max(s[1] + s[0].shape[1] / SPRITE for s in sprites) + 2
        y1 = max(s[2] + s[0].shape[0] / SPRITE for s in sprites) + 2
        origin = (-x0 * SPRITE, -y0 * SPRITE)
        canvas = np.zeros((int((y1 - y0) * SPRITE) + 1, int((x1 - x0) * SPRITE) + 1), np.float32)
        for alpha, x, y in sprites:
            _paste(canvas, alpha, x, y, origin)
        layers.append(warp(canvas, origin, SPRITE, quad, image.shape, 1, cv2.INTER_CUBIC, sag))
    layers = [l for l in layers if l is not None]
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
    patch = onto[y0:y1, x0:x1].copy()
    if len(ys):
        inside = mask[y0:y1, x0:x1] > 0
        paper, px, py = background(image, model, avoid)
        rows, cols = np.nonzero(inside)
        patch[rows, cols] = paper[rows + y0 - py, cols + x0 - px]
    if layers:
        ink = np.zeros(patch.shape[:2], np.float32)
        for alpha, x, y in layers:
            view = ink[y-y0:y-y0+alpha.shape[0], x-x0:x-x0+alpha.shape[1]]
            np.maximum(view, alpha, out=view)
        colour = np.broadcast_to(_rgb(style.color), patch.shape).astype(np.float32)
        if style.texture and model.light:
            # New ink sits in the same light and shadow as the paper around it.
            soft = cv2.GaussianBlur(patch, (0, 0), max(2, .3 * model.style.size)).astype(np.float32)
            shade = (soft @ np.float32([.299, .587, .114]) + 4) / (_usual_paper(model, avoid, image) + 4)
            colour = colour * np.clip(shade ** model.light, .25, 2.5)[..., None]
        if style.texture and finish.grain > .3:
            rng = np.random.default_rng(x0 * 7919 + y0)
            noise = cv2.GaussianBlur(rng.normal(size=ink.shape).astype(np.float32), (0, 0), .6)
            colour = colour + (noise / noise.std() * finish.grain)[..., None]
        mixed = patch * (1 - ink[..., None]) + colour * ink[..., None]
        # Leave pixels without new ink exactly as they were.
        patch = np.where(ink[..., None] > .004, np.clip(np.round(mixed), 0, 255), patch)
    return Painted(patch.astype(np.uint8), x0, y0, bool(overflow), reused / total if total else 1.0)


def _usual_paper(model, avoid, image):
    """Brightness of the paper under the original text, which its colour was measured on."""
    paper, x, y = background(image, model, avoid)
    inside = geo.fill(paper.shape, [model.quad], (x, y)) > 0
    return float(np.median(paper[inside] @ np.float32([.299, .587, .114]))) if inside.any() else 128.0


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


def _shrink(text, quad, style, model, font, renderer):
    """Largest size at which the text fits its box."""
    if not lay_out(text, quad, style, model, font, renderer)[1]:
        return style
    low, high = .2, 1.0
    for _ in range(8):
        mid = (low + high) / 2
        trial = _scaled(style, mid)
        if lay_out(text, quad, trial, model, font, renderer)[1]:
            high = mid
        else:
            low = mid
    return _scaled(style, low)


def _scaled(style, k):
    return replace(style, size=style.size * k, letter_spacing=style.letter_spacing * k,
                   line_height=style.line_height * k)
