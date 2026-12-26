"""Remove ink while keeping the paper, print screen or photo behind it."""
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


def wide_blur(image, sigma):
    """Gaussian blur. Wide ones work on a small copy, which looks the same and is far quicker."""
    k = int(sigma // 4)
    h, w = image.shape[:2]
    if k < 2 or min(h, w) < 4 * k:
        return cv2.GaussianBlur(image, (0, 0), sigma)
    small = cv2.resize(image, (-(-w // k), -(-h // k)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


class TeleaInpainter:
    name = "telea"

    def fill(self, image, mask, avoid):
        return cv2.inpaint(image, (mask > 0).astype(np.uint8), 3, cv2.INPAINT_TELEA)


class TextureInpainter:
    """Smooth colour from the surroundings plus real texture copied from clean pixels."""
    name = "texture"

    def fill(self, image, mask, avoid):
        hole = mask > 0
        if not hole.any():
            return image.copy()
        source = image.astype(np.float32)
        blocked = hole | (avoid > 0)
        base = self._smooth(source, hole, blocked)
        out = np.where(hole[..., None], base, source)
        rows = np.flatnonzero(hole.any(1))
        tall = rows[-1] - rows[0] + 1
        tile = int(np.clip(tall * .6, 12, 48))
        detail = source - self._smooth(source, np.ones_like(hole), blocked)
        out = self._texture(out, base, detail, source, hole, blocked, tile)
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    def _smooth(self, source, hole, blocked):
        """Diffuse known colours inwards, coarse to fine."""
        known = (~blocked).astype(np.float32)
        if known.sum() < 8:
            known = (~hole).astype(np.float32)
        result, weight = np.zeros_like(source), np.zeros(source.shape[:2], np.float32)
        # Narrow kernels win where they can see clean pixels; wide ones fill the rest.
        for sigma in (2, 4, 8, 16, 32, 64):
            seen = wide_blur(known, sigma)
            colour = wide_blur(source * known[..., None], sigma)
            share = np.clip(seen * 3, 0, 1) * (1 - weight)
            result += colour / np.maximum(seen, 1e-6)[..., None] * share[..., None]
            weight += share
        rest = weight < 1e-3
        result /= np.maximum(weight, 1e-3)[..., None]
        if rest.any():
            result[rest] = source[known > 0].mean(0) if known.any() else source.mean((0, 1))
        return result

    def _texture(self, out, base, detail, source, hole, blocked, tile):
        h, w = hole.shape
        step = max(4, tile * 3 // 4)
        weight = np.zeros((h, w), np.float32)
        added = np.zeros_like(out)
        ramp = np.minimum(np.arange(tile) + 1, np.arange(tile, 0, -1)).astype(np.float32)
        window = np.minimum.outer(ramp, ramp)
        clear = (~blocked).astype(np.float32)
        luma = detail @ np.array([.3, .59, .11], np.float32)
        if (~blocked).any():
            # Rules and other marks near the text are not paper texture.
            typical = 1.4826 * float(np.median(np.abs(luma[~blocked])))
            marks = (np.abs(luma) > max(10, 6 * typical)).astype(np.uint8)
            marks = cv2.dilate(marks, np.ones((5, 5), np.uint8)) > 0
            if (marks & ~blocked).sum() < .5 * (~blocked).sum():
                clear[marks] = 0
        noise = self._noise(detail, ~blocked)
        corners = sorted({(max(0, min(y, h - tile)), max(0, min(x, w - tile)))
                          for y in range(-step, h, step) for x in range(-step, w, step)})
        corners = [(y, x) for y, x in corners if hole[y:y+tile, x:x+tile].any()]

        def find(corner):
            y, x = corner
            rng = np.random.default_rng((7, y, x))
            place = self._search(luma, clear, hole, y, x, tile, rng)
            if place is None:
                return noise(rng, *hole[y:y+tile, x:x+tile].shape)
            tall, wide = hole[y:y+tile, x:x+tile].shape
            return detail[place[0]:place[0]+tall, place[1]:place[1]+wide]

        if sys.platform == "emscripten":       # Browsers give Python one thread
            patches = [find(corner) for corner in corners]
        else:
            with ThreadPoolExecutor(6) as pool:
                patches = list(pool.map(find, corners))
        for (y, x), patch in zip(corners, patches):
            win = window[:patch.shape[0], :patch.shape[1]]
            added[y:y+tile, x:x+tile] += patch * win[..., None]
            weight[y:y+tile, x:x+tile] += win
        texture = added / np.maximum(weight, 1e-6)[..., None]
        good = ~blocked
        if good.sum() > 50:                    # Overlapping patches average out some contrast
            have = texture[hole].std(0)
            want = 1.4826 * np.median(np.abs(detail[good]), 0)
            texture = texture * np.clip(want / np.maximum(have, .3), 1, 1.35)
        # Feather one pixel so no outline remains.
        soft = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), .8)
        soft = np.where(hole, np.maximum(soft, .85), 0)[..., None]
        return source * (1 - soft) + (base + texture) * soft

    def _search(self, luma, clear, hole, y, x, tile, rng):
        """Find a nearby patch that is clean and continues the texture around the hole."""
        h, w = hole.shape
        shrink = 2 if tile >= 32 else 1        # Large type does not need a full-size search
        reach = tile * 3
        sy, sx = max(0, y - reach), max(0, x - reach)
        sy, sx = y - (y - sy) // shrink * shrink, x - (x - sx) // shrink * shrink
        ey, ex = min(h, y + tile + reach), min(w, x + tile + reach)
        pick = lambda m, a, b, c, d: m[a:b:shrink, c:d:shrink]
        need = pick(hole, y, y + tile, x, x + tile).astype(np.float32)
        known = pick(clear, y, y + tile, x, x + tile)
        want = pick(luma, y, y + tile, x, x + tile)
        area, dirty = pick(luma, sy, ey, sx, ex), 1 - pick(clear, sy, ey, sx, ex)
        usable = cv2.matchTemplate(dirty, need, cv2.TM_CCORR) < .5
        if not usable.any():
            return None
        if known.sum() >= 12:
            # Squared difference over known pixels, expanded into correlations.
            cost = (cv2.matchTemplate(area ** 2, known, cv2.TM_CCORR)
                    - 2 * cv2.matchTemplate(area, want * known, cv2.TM_CCORR)
                    + float((want ** 2 * known).sum()))
            cost += cv2.matchTemplate(dirty, known, cv2.TM_CCORR) * 3000
            cost /= known.sum()
        else:
            cost = rng.random(usable.shape).astype(np.float32)
        cost = np.where(usable, cost, np.inf).ravel()
        # Choose among the best few so the same patch does not repeat visibly.
        best = np.argpartition(cost, min(6, cost.size - 1))[:6]
        best = best[cost[best] <= cost[best].min() * 1.15 + .5]
        py, px = np.unravel_index(rng.choice(best), usable.shape)
        return max(0, min(sy + py * shrink, h - tile)), max(0, min(sx + px * shrink, w - tile))

    def _noise(self, detail, good):
        deviation = 1.4826 * np.median(np.abs(detail[good]), 0) if good.any() else np.zeros(3)

        def make(rng, h, w):
            field = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), .6)
            return (field / max(field.std(), 1e-6))[..., None] * deviation
        return make
