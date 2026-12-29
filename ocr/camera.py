"""What the camera, scanner and JPEG file did to a page, measured so new pixels get the same.

Shared by text edits and by pictures placed on scans. Everything is learned from the page itself;
nothing here knows how the page was made.
"""
from dataclasses import dataclass, replace
from functools import cached_property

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


def _pick(plane, x, y, most):
    """Corners of the liveliest 8x8 blocks of a plane whose grid starts at (x, y)."""
    down, across = np.arange(y, plane.shape[0] - 7, 8), np.arange(x, plane.shape[1] - 7, 8)
    skip = max(1, int(np.sqrt(len(down) * len(across) / (6 * most))))
    yy, xx = (m.ravel() for m in np.meshgrid(down[::skip], across[::skip], indexing="ij"))
    blocks = plane[yy[:, None, None] + _i[:, None], xx[:, None, None] + _i]
    low, high = blocks.min((1, 2)), blocks.max((1, 2))
    plain = (high < 253) & (low > 2)           # Clipping hides the rounding
    if plain.sum() < 30:
        plain[:] = True
    order = np.argsort(np.where(plain, low - high, 999.))[:min(most, int(plain.sum()))]
    return blocks[order].astype(np.float32)


def _comb(values, table, least=60):
    """How well coefficients sit on multiples of a table: 1 is perfect, None is no evidence."""
    fit, weight = 0.0, 0
    for i in range(8):
        for j in range(8 - i):
            step = table[i, j]
            if step < 3 or i + j == 0:
                continue
            v = values[:, i, j]
            v = v[np.abs(v) > .6 * step]
            if len(v) > 8:
                n = min(len(v), 400)
                fit += float(np.cos(2 * np.pi / step * v).mean()) * n
                weight += n
    return fit / weight if weight >= least else None


def _coefficients(blocks):
    return np.einsum("ia,nab,jb->nij", _DCT, blocks - 128, _DCT, optimize=True)


def _grid(luma):
    """Where block borders are, from the steps between neighbours across them."""
    out = []
    for axis in (1, 0):
        step = np.minimum(np.abs(np.diff(luma, 2, axis=axis)), 12).mean(1 - axis)
        out.append(int(np.argmax([step[(o - 2) % 8::8].mean() + step[(o - 1) % 8::8].mean()
                                  for o in range(8)])))
    return tuple(out)


def _colour(rgb, table):
    """Whether colour was stored at half size, and where its blocks start: (halved, x, y).

    `rgb` starts on the luma grid. Halved colour has blocks of 16 pixels, so its grid can start
    at 0 or 8.
    """
    h, w = rgb.shape[0] // 2 * 2, rgb.shape[1] // 2 * 2
    full, half = [], []
    kernel = np.float32([1, 6, 1]) / 8
    for plane in _ycc(rgb[:h, :w].astype(np.float32))[1:]:
        small = cv2.resize(plane, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        # Decoders blend neighbours when they enlarge colour. Undo that to get what was stored.
        stored = small.copy()
        for _ in range(5):
            stored += small - cv2.sepFilter2D(stored, -1, kernel, kernel, borderType=cv2.BORDER_REPLICATE)
        full.append(plane)
        half.append(stored)
    found = [(.3, True, 0, 0)]                 # The usual choice, when the page has too little colour
    for planes, halved, x, y in [(full, False, 0, 0)] + [(half, True, *at) for at in
                                                         ((0, 0), (8, 0), (0, 8), (8, 8))]:
        if min(planes[0].shape) < 24:
            continue
        blocks = np.concatenate([_pick(p, x // 2, y // 2, 500) for p in planes])
        found.append((_comb(_coefficients(blocks), table, 20) or 0, halved, x, y))
    return max(found, key=lambda f: f[0])[1:]


def find_jpeg(image, most=2000):
    """The compression a page went through at its present size, or None if it left no trace."""
    h, w = image.shape[:2]
    if min(h, w) < 24:
        return None
    # Look closely at the liveliest part; the grid is the same everywhere.
    side = 768
    small = cv2.resize(image, (max(1, w // 16), max(1, h // 16)), interpolation=cv2.INTER_AREA) @ LUMA
    small = np.abs(small - cv2.blur(small, (5, 5)))
    reach = min(side // 16, small.shape[1]), min(side // 16, small.shape[0])
    busy = cv2.boxFilter(small, -1, reach, normalize=False, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    b, a = cv2.minMaxLoc(busy)[3]
    a, b = min(a * 16, max(0, h - side)) // 16 * 16, min(b * 16, max(0, w - side)) // 16 * 16
    crop = image[a:a+side, b:b+side]
    luma = crop.astype(np.float32) @ LUMA
    best = None
    for x, y in dict.fromkeys([(0, 0), _grid(luma)]):
        values = _coefficients(_pick(luma, x, y, most))
        for wide, qualities in ((True, range(20, 97, 2)), (False, None)):
            if not wide:
                if best is None or best[2:] != (x, y):
                    break
                qualities = (best[1] - 1, best[1] + 1)
            for quality in qualities:
                score = _comb(values, _tables(quality)[0])
                if score is not None and (best is None or score > best[0]):
                    best = score, quality, x, y
    if best is None or best[0] < .35:
        return None
    _, quality, x, y = best
    halved, dx, dy = _colour(crop[y:, x:], _tables(quality)[1])
    return Jpeg(quality, halved, x + dx, y + dy)


@dataclass
class Noise:
    """Random variation of flat areas: strength by brightness, colour mix and coarseness."""
    level: np.ndarray                          # Brightness knots
    strength: np.ndarray                       # Standard deviation of luma at each knot
    mix: np.ndarray                            # 3x3, turns unit luma-like noise into RGB
    spectrum: np.ndarray                       # Amplitude at each frequency of a TILE block

    @cached_property
    def mixed(self):
        """Brightness variation of `field`. Colour noise partly cancels out in brightness."""
        return float((self.field(4 * TILE, 4 * TILE, 1) @ LUMA).std())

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


def _levels(plane, tile):
    """Remove the slow part (a tilted, bent plane) of blocks shaped (n, tile, tile, 3)."""
    yy, xx = np.mgrid[-1:1:tile * 1j, -1:1:tile * 1j]
    base = np.stack([np.ones(tile * tile), xx.ravel(), yy.ravel(), (xx * yy).ravel(),
                     (xx ** 2).ravel(), (yy ** 2).ravel()], 1).astype(np.float32)
    base, _ = np.linalg.qr(base)
    flat = plane.reshape(len(plane), -1, 3)
    slow = np.einsum("ik,nkc->nic", base, np.einsum("ik,nic->nkc", base, flat))
    return (flat - slow).reshape(plane.shape)


def _tiles(image, avoid, tile, most):
    """Blocks of the page without anything marked in `avoid`."""
    h, w = image.shape[:2]
    step = max(tile if tile > 16 else 8, int(np.sqrt(h * w / most)))
    yy, xx = (m.ravel() for m in np.meshgrid(np.arange(0, h - tile + 1, step),
                                             np.arange(0, w - tile + 1, step), indexing="ij"))
    if avoid is not None and len(yy):
        total = cv2.integral((avoid > 0).astype(np.uint8))
        clear = total[yy + tile, xx + tile] - total[yy, xx + tile] - total[yy + tile, xx] + total[yy, xx] == 0
        yy, xx = yy[clear], xx[clear]
    side = np.arange(tile)
    return image[yy[:, None, None] + side[:, None], xx[:, None, None] + side].astype(np.float32)


def find_noise(image, avoid=None):
    """Measure noise where the page is flat. `avoid` marks print and other detail.

    Returns None for a page without noise, such as a screenshot.
    """
    for tile in (TILE, TILE // 2):
        tiles = _tiles(image, avoid, tile, 3000)
        if len(tiles) >= 12:
            break
    if len(tiles) < 4:
        return None
    rest = _levels(tiles, tile)
    grey = rest @ LUMA
    spread, light = grey.std((1, 2)), (tiles @ LUMA).mean((1, 2))
    clipped = ((tiles <= 0) | (tiles >= 255)).mean((1, 2, 3)) > .2
    # Texture, print and edges only ever add variation, so the calmest blocks are the noise. Blocks
    # that hold more than noise also have outliers, or are rougher on one side.
    peak = np.abs(grey).max((1, 2)) / np.maximum(spread, .05)
    parts = grey.reshape(len(grey), 2, tile // 2, 2, tile // 2).std((2, 4)).reshape(-1, 4)
    plain = (peak < 5) & (parts.max(1) < 1.5 * parts.min(1) + .8)
    sane = spread < 22                         # Evenly spread print is rougher than any sensor
    if sane.sum() < 4:
        return None
    plain = plain & sane if (plain & sane).sum() >= 12 else sane
    if not plain.all():
        rest, grey, spread, light, clipped = (m[plain] for m in (rest, grey, spread, light, clipped))
    good = ~clipped if (~clipped).sum() >= 4 else np.ones(len(spread), bool)
    rough = spread[good & (spread > .3)]       # Compression can leave whole areas perfectly flat
    floor = float(np.percentile(rough, 10)) if len(rough) else 0.0
    knots, levels = [], []
    order = np.argsort(light)
    for part in np.array_split(order, max(1, min(8, len(order) // 12))):
        part = part[~clipped[part]] if (~clipped[part]).any() else part
        knots.append(float(light[part].mean()))
        levels.append(float(np.percentile(spread[part], 25)))
    # Shot noise doubles over the range of a page. More than that is texture or missed print.
    levels = np.minimum(levels, 2.2 * floor + .2)
    if len(levels) > 2:                        # One brightness that stands out is print, not noise
        padded = np.concatenate([levels[:1], levels, levels[-1:]])
        levels = np.minimum(levels, 1.3 * np.median([padded[:-2], padded[1:-1], padded[2:]], 0))
    if not levels.max() >= .4:                     # Rounding to whole levels alone gives .29
        return None
    calm = np.argsort(np.where(good, spread / np.maximum(np.interp(light, knots, levels), .05), 99))
    calm = calm[:max(4, min(400, len(calm) // 3))]
    if np.median(spread[calm]) < .05:          # The calmest places are perfectly flat: a saved screenshot.
        return None                            # What varies elsewhere belongs to its pictures
    unit = rest[calm] / np.maximum(spread[calm], .05)[:, None, None, None]
    power = (np.abs(np.fft.fft2(unit @ LUMA)) ** 2).mean(0)
    for u, v in ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)):
        power[u, v] = max(power[u, v], .5 * (power[0, 2] + power[2, 0]))   # Lost with the slow part
    values, vectors = np.linalg.eigh(np.cov(unit.reshape(-1, 3).T))
    mix = vectors @ np.diag(np.sqrt(np.maximum(values, 0))) @ vectors.T
    amplitude = np.sqrt(power).astype(np.float32)
    if tile != TILE:
        amplitude = np.fft.ifftshift(cv2.resize(np.fft.fftshift(amplitude), (TILE, TILE)))
    return Noise(np.array(knots), np.array(levels), mix.astype(np.float32), amplitude)


def _before(noise, jpeg):
    """The noise that must go into compression for `noise` to come out."""
    side, raw = 4 * TILE, noise
    dark, bright = noise.level[0], noise.level[-1]
    spots = np.unique(np.round(np.clip(np.linspace(dark, bright, 3), 24, 232)))
    want = np.interp(spots, noise.level, noise.strength)
    gain, colour = np.clip(1 + .3 / np.maximum(want, .3), 1, 1.6), 1.0
    aim = noise.spectrum ** 2 / (noise.spectrum ** 2).sum()
    shape = noise.spectrum.copy()
    tint = lambda m: (m - (m @ LUMA)[..., None]).std()
    grey = np.outer(np.ones(3, np.float32), LUMA)
    for turn in range(5):
        mix = grey @ noise.mix + colour * (noise.mix - grey @ noise.mix)
        raw = Noise(spots, want * gain, mix.astype(np.float32), shape)
        power, tints = 0, []
        for k, (spot, goal) in enumerate(zip(spots, want)):
            flat = np.full((side, side, 3), spot, np.float32)
            out = np.round(jpeg.apply(flat + raw.on(flat, (turn, k)), jpeg.x, jpeg.y)) - spot
            grid = out.reshape(4, TILE, 4, TILE, 3).swapaxes(1, 2).reshape(-1, TILE, TILE, 3)
            rest = _levels(grid, TILE)
            have = float((rest @ LUMA).std((1, 2)).mean())
            gain[k] = np.clip(gain[k] * np.clip(goal / max(have, .05), .6, 1.6), .7, 4)
            power = power + (np.abs(np.fft.fft2(rest @ LUMA)) ** 2).mean(0) / max(have, .05) ** 2
            tints.append(tint(rest) / max(have, .05))
        wanted = tint(noise.field(side, side, 1))
        colour = float(np.clip(colour * np.clip(wanted / max(np.mean(tints), .02), .6, 1.6), .3, 3))
        if not np.any(power):                  # Compression removes all of it at this strength
            continue
        ratio = np.sqrt(aim / np.maximum(power / power.sum(), 1e-9))
        ratio = np.fft.ifftshift(cv2.GaussianBlur(np.fft.fftshift(np.clip(ratio, .4, 2.5)).astype(
            np.float32), (0, 0), 1))
        shape = shape * np.clip(ratio, .7, 1.4)
    return replace(raw, strength=want * gain, spectrum=shape)


@dataclass
class Camera:
    noise: Noise | None                        # As it is on the page
    jpeg: Jpeg | None

    @cached_property
    def raw(self):
        """The noise before compression, which takes some of it away."""
        return _before(self.noise, self.jpeg) if self.noise and self.jpeg else self.noise

    def develop(self, clean, x, y, seed=0, noise=True):
        """Give clean pixels, whose corner is at page position (x, y), the look of the page."""
        out = clean.astype(np.float32)
        if noise and self.noise is not None:
            out = out + self.raw.on(out, (seed, x, y))
        return self.jpeg.apply(out, x, y) if self.jpeg else np.clip(out, 0, 255)


def study(image, avoid=None):
    return Camera(find_noise(image, avoid), find_jpeg(image))
