"""Draw text with FreeType (through Pillow) and place it with a homography."""
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .. import geometry as geo
from .. import shaping
from ..catalog import catalog, load


@lru_cache(96)                                  # Each open font holds up to a megabyte
def _handle(font_id, size):
    return load(catalog.get(font_id), size)


def handle(font, size):
    return _handle(font.id, max(1.0, round(float(size), 2)))


@lru_cache(20000)
def _length(font_id, text):
    return _handle(font_id, 200.0).getlength(text) / 200


def advances(text, font):
    """Pen position of each character and the end, in em units, with pair kerning.

    For Hindi these are the positions of whole letters: a conjunct with its vowel sign is one.
    """
    if shaping.shaped(text):
        return shaping.glyphs(text, font)[1]
    pen, out = 0.0, [0.0]
    for i, char in enumerate(text):
        pen += _length(font.id, char)
        if i + 1 < len(text):
            pair = text[i:i+2]
            pen += _length(font.id, pair) - _length(font.id, pair[0]) - _length(font.id, pair[1])
        out.append(pen)
    return out


def coverage(words, font, size, spacing=0.0, stretch=1.0, margin=2):
    """Ink coverage of words given as (text, x) on one baseline.

    Returns the array and the position of the baseline origin inside it.
    """
    face = handle(font, size)
    glyphs, stamps = [], []
    for text, x in words:
        if shaping.shaped(text):
            at = x / stretch
            drawn = shaping.draw(text, font, size, at - np.floor(at), spacing / stretch)
            if drawn:
                ink, ox, oy = drawn
                stamps.append((ink, int(np.floor(at)) - ox, -oy))
            continue
        for char, pen in zip(text, advances(text, font)):
            glyphs.append((char, x / stretch + pen * size))
        if spacing:
            n = len(text)
            for k in range(n):
                char, at = glyphs[-n + k]
                glyphs[-n + k] = (char, at + k * spacing / stretch)
    boxes = [face.getbbox(c, anchor="ls") for c, _ in glyphs]
    left = min([x + b[0] for (_, x), b in zip(glyphs, boxes)] + [x for _, x, _ in stamps], default=0)
    right = max([x + b[2] for (_, x), b in zip(glyphs, boxes)] +
                [x + a.shape[1] for a, x, _ in stamps], default=1)
    top = min([b[1] for b in boxes] + [y for *_, y in stamps], default=0)
    bottom = max([b[3] for b in boxes] + [y + a.shape[0] for a, _, y in stamps], default=1)
    ox, oy = margin - int(np.floor(left)), margin - int(np.floor(top))
    w, h = int(np.ceil(right)) + ox + margin, int(np.ceil(bottom)) + oy + margin
    canvas = Image.new("L", (max(1, w), max(1, h)))
    draw = ImageDraw.Draw(canvas)
    for char, x in glyphs:
        draw.text((ox + x, oy), char, font=face, fill=255, anchor="ls")
    alpha = np.asarray(canvas, np.float32) / 255
    if stamps:
        alpha = alpha.copy()
    for ink, x, y in stamps:
        view = alpha[oy+y:oy+y+ink.shape[0], ox+x:ox+x+ink.shape[1]]
        np.maximum(view, ink, out=view)
    if abs(stretch - 1) > 1e-3:
        alpha = cv2.resize(alpha, (max(1, round(alpha.shape[1] * stretch)), alpha.shape[0]),
                           interpolation=cv2.INTER_LINEAR)
        ox = ox * stretch
    return alpha, (ox, oy)


def soften(alpha, finish):
    if finish.press is not None:
        return finish.press.shape(alpha)
    if finish.blur > .05:
        alpha = cv2.GaussianBlur(alpha, (0, 0), finish.blur)
    return np.clip(alpha * finish.gain, 0, 1)


def warp(canvas, origin, scale, quad, shape, pad, filter=cv2.INTER_LINEAR, sag=0.0, limits=(0, 1)):
    """Place a rectified canvas on the page. `origin` is its rectified (0, 0)."""
    h, w = canvas.shape[:2]
    corners = [[0, 0], [w, 0], [w, h], [0, h]]
    matrix = geo.homography(quad)
    points = (np.array(corners, float) - origin) / scale
    if sag:                                    # The curve can bulge past straight corners
        points = np.concatenate([points + [0, 0], points + [0, sag], points + geo.curve(
            points[:, :1], geo.size(quad)[0], sag) * [0, 1]])
    page = geo.project(matrix, points)
    x0, y0, x1, y1 = geo.bbox(page, shape, pad)
    if x1 <= x0 or y1 <= y0:
        return None
    if sag:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        flat = geo.project(np.linalg.inv(matrix), np.stack([xx + .5, yy + .5], -1))
        flat[:, 1] -= geo.curve(flat[:, 0], geo.size(quad)[0], sag)
        maps = (flat * scale + origin - .5).astype(np.float32).reshape(y1 - y0, x1 - x0, 2)
        return np.clip(cv2.remap(canvas, maps, None, filter), *limits), x0, y0
    to_canvas = np.array([[scale, 0, origin[0]], [0, scale, origin[1]], [0, 0, 1]], float) @ \
        np.linalg.inv(matrix) @ np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], float)
    half = lambda s: np.array([[1, 0, s], [0, 1, s], [0, 0, 1]], float)
    out = cv2.warpPerspective(canvas, half(-.5) @ to_canvas @ half(.5), (x1 - x0, y1 - y0),
                              flags=filter | cv2.WARP_INVERSE_MAP)
    return np.clip(out, *limits), x0, y0


class PillowRenderer:
    name = "pillow"

    def advance(self, text, style, font):
        return (advances(text, font)[-1] * style.size +
                shaping.gaps(text) * style.letter_spacing) * style.stretch

    def draw(self, words, quad, style, font, finish, shape, sag=0.0):
        words = [w for w in words if w.text]
        if not words:
            return None
        k = 4 if style.size < 80 else 2 if style.size < 260 else 1
        parts = []
        rows = {}
        for word in words:
            rows.setdefault(word.baseline, []).append((word.text, word.x * k))
        for baseline, row in rows.items():
            alpha, origin = coverage(row, font, style.size * k,
                                     style.letter_spacing * style.stretch * k, style.stretch)
            parts.append((alpha, -origin[0], baseline * k - origin[1]))
        left = int(np.floor(min(x for _, x, _ in parts)))
        top = int(np.floor(min(y for *_, y in parts)))
        right = int(np.ceil(max(x + a.shape[1] for a, x, _ in parts))) + 1
        bottom = int(np.ceil(max(y + a.shape[0] for a, _, y in parts))) + 1
        if (right - left) * (bottom - top) > 400_000_000:
            raise ValueError("This text is too large to draw.")
        canvas = np.zeros((bottom - top, right - left), np.float32)
        for alpha, x, y in parts:
            x, y = round(x - left), round(y - top)
            view = canvas[y:y+alpha.shape[0], x:x+alpha.shape[1]]
            np.maximum(view, alpha[:view.shape[0], :view.shape[1]], out=view)
        if k > 1:                              # Average down to one page pixel
            canvas = cv2.blur(canvas, (k, k), borderType=cv2.BORDER_CONSTANT)
        pad = finish.press.pad if finish.press is not None else 3 * finish.blur + 2
        placed = warp(canvas, (-left, -top), k, quad, shape, pad, sag=sag)
        if placed is None:
            return None
        alpha, x, y = placed
        return soften(alpha, finish), x, y
