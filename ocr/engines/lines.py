"""Steps every PaddleOCR runtime shares, whatever runs the models."""
import numpy as np

from .. import geometry as geo
from ..interfaces import OcrLine


def upright(quad, turned):
    """Put a detected quad in reading order. `turned` means the text was upside down."""
    quad = np.asarray(quad, float)
    width = np.hypot(*(quad[1] - quad[0]))
    height = np.hypot(*(quad[3] - quad[0]))
    if height >= 1.5 * width:                  # PaddleOCR turns tall crops anticlockwise
        quad = np.roll(quad, -1, 0)
    return np.roll(quad, -2, 0) if turned else quad


def join(image, lines):
    """Reunite one line that was detected as overlapping pieces, by reading it again.

    A generator: yields a crop to recognise, receives (text, score) and returns the lines.
    """
    i = 0
    while i < len(lines):
        for j in range(i + 1, len(lines)):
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
