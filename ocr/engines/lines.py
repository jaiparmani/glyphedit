"""Steps every PaddleOCR runtime shares, whatever runs the models."""
import numpy as np

from .. import geometry as geo
from ..interfaces import OcrLine
from ..shaping import shaped


SURE = .97                                     # Lines below this are read a second time


def upright(quad, turned):
    """Put a detected quad in reading order. `turned` means the text was upside down."""
    quad = np.asarray(quad, float)
    width = np.hypot(*(quad[1] - quad[0]))
    height = np.hypot(*(quad[3] - quad[0]))
    if height >= 1.5 * width:                  # PaddleOCR turns tall crops anticlockwise
        quad = np.roll(quad, -1, 0)
    return np.roll(quad, -2, 0) if turned else quad


def settle(image, lines):
    """Read doubtful lines again both ways round, then reunite broken ones.

    The orientation step sometimes turns a correct line upside down. Only letters that look alike
    both ways survive that ("PARKING" gives "AN"), and with little confidence. A second reading
    counts only when it is surer and not shorter, so nothing is ever guessed.

    A generator: yields a crop to recognise, receives (text, score) and returns the lines.
    """
    for i, line in enumerate(lines):
        if line.confidence > SURE or shaped(line.text):    # Hindi was settled by hindi.pick
            continue
        crop = geo.rectify(image, line.quad)
        for turned in (False, True):
            text, score = yield np.ascontiguousarray(np.rot90(crop, 2)) if turned else crop
            now = lines[i]
            if score > now.confidence and len(text) >= len(now.text.strip()):
                lines[i] = OcrLine(text, score, np.roll(line.quad, -2, 0) if turned else line.quad)
    lines = yield from join(image, [v for v in lines if v.text.strip() and v.confidence > .3])
    return ordered(lines)


def ordered(lines):
    """Pages scanned sideways or upside down, in the order they are read once turned."""
    if not lines:
        return lines
    along = np.sum([v.quad[1] - v.quad[0] for v in lines], 0)
    quarter = round(np.degrees(np.arctan2(along[1], along[0])) / 90) % 4
    if not quarter:
        return lines
    turn = {1: lambda p: (-p[0], p[1]), 2: lambda p: (-p[1], -p[0]), 3: lambda p: (p[0], -p[1])}[quarter]
    tall = np.median([geo.size(v.quad)[1] for v in lines])
    left = sorted(lines, key=lambda v: turn(v.quad.mean(0)))
    out = []
    while left:                                # One row at a time, from its start to its end
        first = turn(left[0].quad.mean(0))[0]
        row = [v for v in left if turn(v.quad.mean(0))[0] - first < .5 * tall]
        out += sorted(row, key=lambda v: turn(v.quad.mean(0))[1])
        left = left[len(row):]
    return out


def join(image, lines, hindi=False):
    """Reunite one line that was detected as overlapping pieces, by reading it again.

    A generator: yields a crop to recognise, receives (text, score) and returns the lines. Pieces
    with Hindi need the recogniser that knows it, so they are only joined when `hindi` is set.
    """
    i = 0
    while i < len(lines):
        for j in range(i + 1, len(lines)):
            if (shaped(lines[i].text) or shaped(lines[j].text)) != hindi:
                continue
            quad = _shared(lines[i], lines[j])
            if quad is None:
                continue
            text, score = yield geo.rectify(image, quad)
            longest = max(len(lines[i].text), len(lines[j].text))
            if score > .8 and len(text) >= longest:
                lines[i] = OcrLine(text, score, quad)
                del lines[j]
                i = -1
                break
        i += 1
    return lines


def _shared(a, b):
    """The quad around two pieces of one line, or None if they are separate."""
    if abs((geo.angle(a.quad) - geo.angle(b.quad) + 180) % 360 - 180) > 6:
        return None
    ha, hb = geo.size(a.quad)[1], geo.size(b.quad)[1]
    if max(ha, hb) > 1.7 * min(ha, hb):
        return None
    turn = np.radians((geo.angle(a.quad) + geo.angle(b.quad)) / 2)
    u = np.array([np.cos(turn), np.sin(turn)])
    v = np.array([-u[1], u[0]])
    if abs((a.quad.mean(0) - b.quad.mean(0)) @ v) > .35 * min(ha, hb):
        return None
    xa, xb = a.quad @ u, b.quad @ u
    if min(xa.max(), xb.max()) - max(xa.min(), xb.min()) <= 0:
        return None
    return geo.bound(np.concatenate([a.quad, b.quad]), u)
