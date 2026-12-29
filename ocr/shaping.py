"""Shaped text for scripts whose letters change and join: Devanagari.

Pillow places one character after the other, which is wrong for conjuncts and vowel signs.
HarfBuzz chooses, orders and draws the glyphs here, the same way on a computer, the server and in
the browser. Lengths are in em units unless a size is given.
"""
import re
from functools import lru_cache

import numpy as np

DEVANAGARI = re.compile("[\u0900-\u0963\u0966-\u097f\ua8e0-\ua8ff]")     # Not the shared danda
LATIN = re.compile("[A-Za-z\u00c0-\u024f]")
# Signs that attach to the letter before them, and the joiners.
_MARK = "\u0900-\u0903\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962\u0963\u200c\u200d"
_CLUSTER = re.compile(
    f"(?:[\u0904-\u0939\u0958-\u0961\u0972-\u097f]\u093c?(?:\u094d[\u200c\u200d]?"
    f"[\u0904-\u0939\u0958-\u0961\u0972-\u097f]\u093c?)*[{_MARK}]*)|.[{_MARK}]*", re.S)
JOINERS = "\u200c\u200d"                      # Invisible, but they choose between forms of a conjunct
UNIT = 1000                                    # HarfBuzz units per em when shaping


def shaped(text):
    """Whether text needs shaping."""
    return bool(DEVANAGARI.search(text))


def clusters(text):
    """Letters as a reader sees them: a conjunct with its vowel sign is one."""
    return _CLUSTER.findall(text)


def runs(text):
    """Pieces of one script. HarfBuzz shapes one script at a time."""
    out = []
    for cluster in clusters(text):
        script = "deva" if DEVANAGARI.search(cluster) or cluster in "।॥" else \
            "latn" if LATIN.search(cluster) else None
        if out and (script is None or out[-1][1] in (None, script)):
            out[-1] = (out[-1][0] + cluster, out[-1][1] or script)
        else:
            out.append((cluster, script))
    return [(piece, script or "latn") for piece, script in out]


@lru_cache(32)
def _face(path, index):
    import uharfbuzz as hb
    return hb.Face(hb.Blob.from_file_path(path), index)


@lru_cache(64)
def _font(path, index, axes):
    import uharfbuzz as hb
    font = hb.Font(_face(path, index))
    font.scale = (UNIT, UNIT)
    if axes:
        font.set_variations(dict(axes))
    return font


def _open(font):
    return _font(font.path, font.index, tuple((font.axes or {}).items()))


@lru_cache(4000)
def _glyphs(path, index, axes, text):
    """([(glyph, x, y, cluster number)], pen after each cluster)."""
    import uharfbuzz as hb
    font = _font(path, index, axes)
    out, pens, pen, count = [], [0.0], 0.0, 0
    for piece, script in runs(text):
        buffer = hb.Buffer()
        buffer.add_str(piece)
        buffer.direction, buffer.script = "ltr", {"deva": "Deva", "latn": "Latn"}[script]
        buffer.language = "hi" if script == "deva" else "en"
        hb.shape(font, buffer)
        parts = clusters(piece)
        starts = np.cumsum([0] + [len(p) for p in parts])
        ends = {}
        for info, at in zip(buffer.glyph_infos, buffer.glyph_positions):
            k = int(np.searchsorted(starts, info.cluster, "right")) - 1
            out.append((info.codepoint, (pen + at.x_offset) / UNIT, at.y_offset / UNIT, count + k))
            pen += at.x_advance
            ends[k] = pen / UNIT
        for k in range(len(parts)):            # A ligature can take in a whole cluster
            pens.append(ends.get(k, pens[-1]))
        count += len(parts)
    return out, pens


def glyphs(text, font):
    return _glyphs(font.path, font.index, tuple((font.axes or {}).items()), text)


def missing(text, font):
    """Letters the font has no shape for."""
    hb = _open(font)
    return sorted({c for c in text if c not in " \u200c\u200d" and not hb.get_nominal_glyph(ord(c))})


def draw(text, font, size, x=0.0, spacing=0.0):
    """Ink coverage of a word whose pen starts at `x`, and the position of the origin in it."""
    import uharfbuzz as hb
    raster, handle = hb.RasterDraw(), _open(font)
    k = size / UNIT
    for glyph, gx, gy, cluster in glyphs(text, font)[0]:
        raster.transform = (k, 0, 0, k, x + gx * size + cluster * spacing, gy * size)
        raster.draw_glyph(handle, glyph)
    image = raster.render()
    if image is None or not image.extents.width or not image.extents.height:
        return None
    e = image.extents
    ink = np.frombuffer(image.buffer, np.uint8).reshape(e.height, e.stride)[::-1, :e.width]
    return ink.astype(np.float32) / 255, -e.x_origin, e.height + e.y_origin


@lru_cache(20000)
def _measure(path, index, axes, text):
    from .interfaces import Font
    font = Font("", path, index, "", "", 0, False, "", dict(axes) or None)
    if missing(text, font):
        return (np.nan,) * 6
    em = 256
    drawn = draw(text, font, em)
    if drawn is None:
        return (np.nan,) * 6
    ink, ox, oy = drawn
    rows, cols = np.flatnonzero(ink.max(1) > .5), np.flatnonzero(ink.max(0) > .5)
    if not len(rows):
        return (np.nan,) * 6
    return (_glyphs(path, index, axes, text)[1][-1], (cols[0] - ox) / em, (cols[-1] + 1 - ox) / em,
            (oy - rows[0]) / em, (oy - rows[-1] - 1) / em, float(ink.sum()) / em / em)


def gaps(text):
    """Places inside a word where letter spacing goes."""
    return max(0, (len(clusters(text)) if shaped(text) else len(text)) - 1)


def measure(text, font):
    """Advance, ink left, right, top, bottom (up is positive) and ink area, or NaN."""
    return _measure(font.path, font.index, tuple((font.axes or {}).items()), text)
