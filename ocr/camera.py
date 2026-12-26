"""What the camera, scanner and JPEG file did to a page, measured so new pixels get the same.

Shared by text edits and by pictures placed on scans. Everything is learned from the page itself;
nothing here knows how the page was made.
"""
from dataclasses import dataclass

import cv2
import numpy as np

LUMA = np.float32([.299, .587, .114])
TILE = 32                                      # Side of the blocks the noise is studied in
# The tables of the JPEG standard. Nearly every encoder scales these.
_Y = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57,
               69, 56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64,
               81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103,
               99], float).reshape(8, 8)
_C = np.full((8, 8), 99.)
_C[:4, :4] = [[17, 18, 24, 47], [18, 21, 26, 66], [24, 26, 56, 99], [47, 66, 99, 99]]
_i = np.arange(8)
_DCT = np.where(_i[:, None] == 0, np.sqrt(1 / 8), .5 * np.cos((2 * _i + 1) * _i[:, None] * np.pi / 16))


def _tables(quality):
    k = 50 / quality if quality < 50 else 2 - quality / 50
    return tuple(np.clip(np.floor(t * k + .5), 1, 255) for t in (_Y, _C))


def _ycc(rgb):
    y = rgb @ LUMA
    return y, (rgb[..., 2] - y) * .564 + 128, (rgb[..., 0] - y) * .713 + 128


def _blocks(plane):
    h, w = plane.shape[0] // 8 * 8, plane.shape[1] // 8 * 8
    return plane[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)


def _quantised(plane, table):
    """Send a plane, whose sides are multiples of 8, through JPEG's rounding."""
    blocks = _DCT @ (_blocks(plane) - 128) @ _DCT.T
    blocks = _DCT.T @ (np.round(blocks / table) * table) @ _DCT + 128
    return blocks.transpose(0, 2, 1, 3).reshape(plane.shape)


@dataclass
class Jpeg:
    quality: int
    halved: bool                               # Colour stored at half size
    x: int = 0                                 # Where the block grid starts
    y: int = 0

    def apply(self, rgb, x, y):
        """Compress pixels whose corner is at page position (x, y)."""
        cell = 16 if self.halved else 8
        left, top = (x - self.x) % cell, (y - self.y) % cell
        h, w = rgb.shape[:2]
        full = np.pad(rgb.astype(np.float32), ((top, -(top + h) % cell), (left, -(left + w) % cell),
                                               (0, 0)), "edge")
        luma, chroma = _tables(self.quality)
        planes = list(_ycc(full))
        planes[0] = _quantised(planes[0], luma)
        for i in (1, 2):
            if self.halved:
                small = cv2.resize(planes[i], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
                planes[i] = cv2.resize(_quantised(small, chroma).astype(np.float32),
                                       full.shape[1::-1], interpolation=cv2.INTER_LINEAR)
            else:
                planes[i] = _quantised(planes[i], chroma)
        l, b, r = planes[0], planes[1] - 128, planes[2] - 128
        out = np.stack([l + 1.402 * r, l - .344136 * b - .714136 * r, l + 1.772 * b], -1)
        return np.clip(out[top:top+h, left:left+w], 0, 255).astype(np.float32)


def find_jpeg(image, most=1500):
    """The compression a page went through at its present size, or None if it left no trace."""
    h, w = image.shape[:2]
    a, b = max(0, (h - most) // 32 * 16), max(0, (w - most) // 32 * 16)
    crop = image[a:a+most, b:b+most].astype(np.float32)
    luma, blue, _ = _ycc(crop)
    # Steps between neighbours are larger across block borders.
    def border(axis):
        step = np.abs(np.diff(luma, 2, axis=axis))
        step = np.minimum(step, 12).mean(1 - axis)
        score = np.array([step[(o - 2) % 8::8].mean() + step[(o - 1) % 8::8].mean() for o in range(8)])
        return score
    spots = [(0, 0)]
    found = int(np.argmax(border(1))), int(np.argmax(border(0)))
    if found != (0, 0):
        spots.append(found)
    best = None
    for x, y in spots:
        blocks = _blocks(luma[y:, x:])
        plain = (blocks.max((2, 3)) < 253) & (blocks.min((2, 3)) > 2)
        if plain.sum() < 30:
            plain[:] = True
        values = (_DCT @ (blocks[plain] - 128) @ _DCT.T)[:20000]
        for quality in range(20, 97):
            table, fit = _tables(quality)[0], []
            for i in range(8):
                for j in range(8 - i):
                    step = table[i, j]
                    if step < 3 or i + j == 0:
                        continue
                    v = values[:, i, j]
                    v = v[np.abs(v) > .6 * step]
                    if len(v) > 8:
                        fit.append((np.cos(2 * np.pi * v / step).mean(), min(len(v), 400)))
            if sum(n for _, n in fit) < 60:
                continue
            score = np.average([f for f, _ in fit], weights=[n for _, n in fit])
            if best is None or score > best[0]:
                best = score, quality, x, y
    if best is None or best[0] < .35:
        return None
    rough = lambda p: float(np.abs(np.diff(p, 2, axis=1)).mean())
    half = cv2.resize(cv2.resize(blue, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA),
                      blue.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return Jpeg(best[1], bool(rough(blue - half) < .45 * rough(blue) + .15), best[2], best[3])


@dataclass
class Noise:
    """Random variation of flat areas: strength by brightness, colour mix and coarseness."""
    level: np.ndarray                          # Brightness knots
    strength: np.ndarray                       # Standard deviation of luma at each knot
    mix: np.ndarray                            # 3x3, turns unit luma-like noise into RGB
    spectrum: np.ndarray                       # Amplitude at each frequency of a TILE block

    def field(self, h, w, seed):
        """Unit-strength RGB noise with the page's coarseness and colour."""
        rng = np.random.default_rng(seed)
        H, W = cv2.getOptimalDFTSize(max(h, TILE)), cv2.getOptimalDFTSize(max(w, TILE))
        shape = cv2.resize(np.fft.fftshift(self.spectrum).astype(np.float32), (W, H),
                           interpolation=cv2.INTER_LINEAR)
        shape = np.fft.ifftshift(shape)
        out = np.stack([np.fft.ifft2(np.fft.fft2(rng.normal(size=(H, W))) * shape).real
                        for _ in range(3)], -1)
        out /= max(out.std(), 1e-6)
        return (out[:h, :w] @ self.mix.T).astype(np.float32)

    def on(self, rgb, seed):
        """Noise to add to clean pixels `rgb`."""
        strength = np.interp(rgb.astype(np.float32) @ LUMA, self.level, self.strength)
        return self.field(*rgb.shape[:2], seed) * strength[..., None].astype(np.float32)


def find_noise(image, avoid=None):
    """Measure noise where the page is flat. `avoid` marks print and other detail."""
    h, w = image.shape[:2]
    step = max(TILE, int(np.sqrt(h * w / 4000)))
    tiles, where = [], []
    for y in range(0, h - TILE + 1, step):
        for x in range(0, w - TILE + 1, step):
            if avoid is None or not avoid[y:y+TILE, x:x+TILE].any():
                tiles.append(image[y:y+TILE, x:x+TILE])
    if len(tiles) < 4:
        return None
    tiles = np.stack(tiles).astype(np.float32)
    yy, xx = np.mgrid[-1:1:TILE * 1j, -1:1:TILE * 1j]
    base = np.stack([np.ones(TILE * TILE), xx.ravel(), yy.ravel(), (xx * yy).ravel(),
                     (xx ** 2).ravel(), (yy ** 2).ravel()], 1)
    flat = tiles.reshape(len(tiles), -1, 3)
    solve = base @ np.linalg.pinv(base)
    rest = (flat - np.einsum("ij,njk->nik", solve, flat)).reshape(tiles.shape).astype(np.float32)
    grey = rest @ LUMA
    spread, light = grey.std((1, 2)), (tiles @ LUMA).mean((1, 2))
    clipped = ((tiles <= 0) | (tiles >= 255)).mean((1, 2, 3)) > .2
    # Texture and edges only ever add variation, so the calmest blocks at a brightness are noise.
    knots, levels = [], []
    order = np.argsort(light)
    for part in np.array_split(order, max(1, min(8, len(order) // 12))):
        part = part[~clipped[part]] if (~clipped[part]).any() else part
        knots.append(float(light[part].mean()))
        levels.append(float(np.percentile(spread[part], 25)))
    calm = np.argsort(spread / np.maximum(np.interp(light, knots, levels), .05))
    calm = calm[:max(4, len(calm) // 3)]
    unit = rest[calm] / np.maximum(spread[calm], .05)[:, None, None, None]
    power = (np.abs(np.fft.fft2(unit @ LUMA)) ** 2).mean(0)
    power[0, 0] = min(power[0, 1], power[1, 0])
    pixels = unit.reshape(-1, 3)
    values, vectors = np.linalg.eigh(np.cov(pixels.T))
    mix = vectors @ np.diag(np.sqrt(np.maximum(values, 0))) @ vectors.T
    return Noise(np.array(knots), np.array(levels), mix.astype(np.float32), np.sqrt(power))


@dataclass
class Camera:
    noise: Noise | None
    jpeg: Jpeg | None

    def develop(self, clean, x, y, seed=0, noise=True):
        """Give clean pixels, whose corner is at page position (x, y), the look of the page."""
        out = clean.astype(np.float32)
        if noise and self.noise is not None:
            out = out + self.noise.on(out, (seed, x, y))
        return self.jpeg.apply(out, x, y) if self.jpeg else np.clip(out, 0, 255)


def study(image, avoid=None):
    return Camera(find_noise(image, avoid), find_jpeg(image))
