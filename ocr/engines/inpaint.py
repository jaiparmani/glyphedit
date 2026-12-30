"""Remove ink while keeping the paper, print screen or photo behind it."""
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


ROOM = None                                    # Most pixels to fill at once. None: no limit


def wide_blur(image, sigma):
    """Gaussian blur. Wide ones work on a small copy, which looks the same and is far quicker."""
    h, w = image.shape[:2]
    k = min(int(sigma // 4), min(h, w) // 8)
    if k < 2:
        return cv2.GaussianBlur(image, (0, 0), sigma)
    small = cv2.resize(image, (-(-w // k), -(-h // k)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _along(image, sigma, upright=False):
    """Blur along rows, or columns. Three running means cost the same at any width."""
    n = 2 * int(round(sigma)) + 1
    for _ in range(3):
        image = cv2.blur(image, (1, n) if upright else (n, 1), borderType=cv2.BORDER_CONSTANT)
    return image


def _relax(value, right, pull, area):
    """One multigrid round for: neighbours are equal, cells with a pull follow it."""
    cross = np.float32([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    around = lambda m: cv2.filter2D(m, -1, cross, borderType=cv2.BORDER_CONSTANT)
    weight = (np.maximum(around(area) + pull, 1e-3) if min(area.shape) > 1 else pull + 1)[..., None]
    mask = area[..., None]
    smooth = lambda v: v + .8 * mask * ((right + around(v * mask)) / weight - v)
    small = min(area.shape) < 6
    for _ in range(30 if small else 2):
        value = smooth(value)
    if small:
        return value
    left = mask * (right + around(value * mask) - weight * value)
    h, w = area.shape
    even = lambda m: cv2.copyMakeBorder(m, 0, h % 2, 0, w % 2, cv2.BORDER_CONSTANT)
    half = lambda m: 4 * cv2.resize(even(m), ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
    coarse_area = (half(area) > 0).astype(np.float32)
    fix = _relax(np.zeros(coarse_area.shape + right.shape[2:], np.float32), half(left), half(pull), coarse_area)
    value = value + mask * np.repeat(np.repeat(fix, 2, 0), 2, 1)[:h, :w]
    for _ in range(2):
        value = smooth(value)
    return value


class TeleaInpainter:
    name = "telea"

    def fill(self, image, mask, avoid):
        return cv2.inpaint(image, (mask > 0).astype(np.uint8), 3, cv2.INPAINT_TELEA)


GREY = np.float32([.3, .59, .11])
HUES = np.float32([[.299, .587, .114], [1, 0, -1], [-.5, 1, -.5]])      # Light and two colour differences


def _pattern(grey, clean, near=None):
    """Strength of what is drawn on the surface, in grey levels, well away from ink."""
    rough = np.abs(cv2.GaussianBlur(grey, (0, 0), 1.5) - cv2.blur(grey, (25, 25)))
    away = cv2.erode(clean.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    if near is not None and (away & near).sum() > 400:
        away &= near
    return float(np.percentile(rough[away], 80)) if away.sum() > 100 else 0.


def halo(image, mask, avoid):
    """The mask plus the ripples and colour stains that compression left around its ink.

    Filling only the ink leaves these as a faint ghost. Other ink, in `avoid`, is not touched.
    """
    ink, others = (mask > 0).astype(np.uint8), avoid > 0
    square = lambda n: np.ones((n, n), np.uint8)
    others &= cv2.dilate(ink, square(5)) == 0
    any_ink = (ink > 0) | (avoid > 0)
    beyond = cv2.dilate(any_ink.astype(np.uint8), square(37)) == 0
    if not ink.any() or beyond.sum() < 400 or TextureInpainter._is_drawn(image, any_ink):
        return mask
    source = image.astype(np.float32)
    if _pattern(source @ GREY, ~any_ink, _around(mask > 0, 64)) > 7.5:
        return mask                            # A photo hides ripples better than any filling
    near = (cv2.dilate(ink, square(35)) > 0) & ~any_ink
    paper = TextureInpainter._smooth(source, ~any_ink & (beyond | ~near), 6.)
    away = source - paper
    grey = away @ GREY
    # Ripples show in brightness. Colour is stored more coarsely and stains whole blocks.
    signs = [cv2.blur(np.abs(grey - cv2.blur(grey, (3, 3))), (5, 5)),
             np.abs(cv2.blur(away - grey[..., None], (5, 5))).max(2)]
    odd, usual_ripple = np.zeros(mask.shape, bool), np.percentile(signs[0][beyond], 50)
    pattern = .5 * float(np.percentile(np.abs(cv2.blur(grey, (3, 3)))[beyond], 80))     # Hides weak stains
    for sign, reach in zip(signs, (17, 35)):
        usual = np.percentile(sign[beyond], (50, 97))
        odd |= (sign > max(usual[1], 1.15 * usual[0], pattern) + .15) & (cv2.dilate(ink, square(reach)) > 0)
    # Anything far stronger than a ripple is a rule or a pattern that belongs to the page.
    contrast = float(np.percentile(np.abs(grey[ink > 0]), 75))
    own = (np.abs(grey) > max(.3 * contrast, 4 * usual_ripple)) & ~any_ink
    own = cv2.dilate(own.astype(np.uint8), square(3)) > 0
    odd = cv2.morphologyEx((odd & ~any_ink | (ink > 0)).astype(np.uint8), cv2.MORPH_CLOSE, square(5)) > 0
    odd = (cv2.dilate(odd.astype(np.uint8), square(3)) > 0) & ~own
    return np.where((odd & ~others) | (ink > 0), 255, 0).astype(np.uint8)


def _around(hole, reach):
    """Everything within reach of the hole."""
    return cv2.boxFilter(hole.astype(np.float32), -1, (2 * int(reach) + 1,) * 2, normalize=False,
                         borderType=cv2.BORDER_CONSTANT) > .5


def bridged(image, hole, blocked, grain=True, turns=16):
    """Fill narrow gaps in a picture: its edges run on across them, straight from side to side.

    Along an edge both sides of a gap look alike, and across it they do not. So each pixel looks
    in `turns` directions and believes those where the nearest pixels on both sides agree.
    """
    source = image.astype(np.float32)
    ys, xs = np.nonzero(hole)
    if not len(ys) or blocked.all():
        return source
    h, w = hole.shape
    seen = (~blocked).astype(np.float32)
    share = cv2.GaussianBlur(seen, (0, 0), .8)
    soft = cv2.GaussianBlur(source * seen[..., None], (0, 0), .8) / np.maximum(share, 1e-3)[..., None]
    depth = float(cv2.distanceTransform(hole.astype(np.uint8), cv2.DIST_L2, 3).max())
    reach = int(5 * depth + 8)
    free = ~blocked
    ways = []
    for turn in np.arange(turns) * np.pi / turns:
        sides = []
        for way in (1, -1):
            dx, dy = way * np.cos(turn), way * np.sin(turn)
            far, found = np.full(len(ys), 1e3, np.float32), np.zeros((len(ys), 3), np.float32)
            y, x = ys, xs
            open_ = np.arange(len(ys))
            for t in range(1, reach + 1):
                u, v = x + int(round(t * dx)), y + int(round(t * dy))
                inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
                clear = np.zeros(len(u), bool)
                clear[inside] = free[v[inside], u[inside]]
                far[open_[clear]], found[open_[clear]] = t, soft[v[clear], u[clear]]
                stay = inside & ~clear
                open_, x, y = open_[stay], x[stay], y[stay]
                if not len(open_):
                    break
            sides.append((far, found))
        (d1, v1), (d2, v2) = sides
        gone = np.minimum(d1, d2) > 999
        apart = np.where(np.maximum(d1, d2) > 999, 60, np.abs(v1 - v2).max(1))
        ways.append((np.where(gone, 0, np.exp(-apart / 5 - np.minimum(d1 + d2, 60) / 4) + 1e-12).astype(np.float32),
                     (v1 * d2[:, None] + v2 * d1[:, None]) / (d1 + d2)[:, None]))
    total = sum(w for w, _ in ways)
    most = sum(w[:, None] * v for w, v in ways) / np.maximum(total, 1e-20)[:, None]
    # A thin line is hit on both sides in one direction only. That does not happen by chance.
    total, value = np.zeros(len(ys), np.float32), np.zeros((len(ys), 3), np.float32)
    for weight, across in ways:
        weight = weight * (1 + 40 * np.clip(np.abs(across - most).max(1) / 40 - .4, 0, 1))
        total += weight
        value += weight[:, None] * across
    out = source.copy()
    good = total > 0
    out[ys[good], xs[good]] = value[good] / total[good][:, None]
    if not good.all():
        out[ys[~good], xs[~good]] = np.median(source[free], 0)
    even = cv2.medianBlur(np.clip(np.round(out), 0, 255).astype(np.uint8), 3)
    out[ys, xs] = even[ys, xs]                 # No teeth where two directions take turns
    if grain:                                  # Real noise from close by, taken along whole blocks
        rough = source - soft
        limit = 3 * 1.4826 * np.median(np.abs(rough[free][::7]), 0) + .5
        left = np.arange(len(ys))
        for k in range(1, 30):
            for dy, dx in ((0, 8 * k), (0, -8 * k), (8 * k, 0), (-8 * k, 0)):
                v, u = ys[left] + dy, xs[left] + dx
                fine = (v >= 0) & (v < h) & (u >= 0) & (u < w)
                fine[fine] = free[v[fine], u[fine]]
                at = left[fine]
                out[ys[at], xs[at]] += np.clip(rough[v[fine], u[fine]], -limit, limit)
                left = left[~fine]
            if not len(left):
                break
    return out


class TextureInpainter:
    """Continues rules and gradients, and copies whole areas of real grain from clean pixels.

    Nothing is averaged. Every removed pixel gets one shift, shared by as many neighbours as
    possible, and takes the exact pixel that lies there. Only the slow change of light is adapted.
    """
    name = "texture"

    def fill(self, image, mask, avoid):
        hole = mask > 0
        if not hole.any():
            return image.copy()
        blocked = hole | (avoid > 0)
        out = image.copy()
        left = hole
        if self._is_drawn(image, blocked):
            out, left = self._exact(image, hole, blocked)
        elif (paper := self._compressed(image, hole, blocked)) is not None:
            out[hole], left = paper, hole & False
        for part, inner in self._parts(left):
            hole = left[part].copy()
            hole[:, :inner.start], hole[:, inner.stop:] = False, False
            if hole.any():
                # What other parts remove is still ink here, so it stays blocked.
                out[part][hole] = self._copied(image[part].astype(np.float32), hole, blocked[part])[hole]
        return out

    @staticmethod
    def _parts(hole):
        """Areas to fill one after another, with their inner columns, where memory is short.

        Wide areas are cut between words, where nothing is removed, so no seam can show.
        """
        h, w = hole.shape
        whole = [((slice(0, h), slice(0, w)), slice(0, w))]
        if not ROOM or h * w <= ROOM or w < 1.5 * h or not hole.any():
            return whole
        margin = int(.35 * h)                  # Paper to copy from on both sides
        width = max(ROOM / h - 2 * margin, h / 2)
        clear = np.flatnonzero(~hole.any(0))
        cuts = [0]
        for k in range(1, int(np.ceil(w / width))):
            at = k * w / np.ceil(w / width)
            near = clear[np.abs(clear - at) < width / 3]
            if len(near):
                cuts.append(int(near[np.abs(near - at).argmin()]))
        cuts = sorted(set(cuts)) + [w]
        parts = []
        for a, b in zip(cuts, cuts[1:]):
            x0, x1 = max(0, a - margin), min(w, b + margin)
            parts.append(((slice(0, h), slice(x0, x1)), slice(a - x0, b - x0)))
        return parts

    # Pages drawn by a computer --------------------------------------------------------------

    @staticmethod
    def _is_drawn(image, blocked):
        """No grain and no compression: beside the ink almost every pixel equals its neighbour."""
        flat = np.ones(image.shape[:2], bool)
        for axis in (0, 1):
            step = np.abs(np.diff(image.astype(np.int16), axis=axis)).max(2) <= 1
            flat &= np.insert(step, 0, True, axis)
        ink = blocked.astype(np.uint8)
        near = (cv2.dilate(ink, np.ones((13, 13), np.uint8)) > cv2.dilate(ink, np.ones((3, 3), np.uint8)))
        return near.sum() > 20 and flat[near].mean() > .9

    @staticmethod
    def _compressed(image, hole, blocked):
        """Colour of paper that was flat before compression put marks around the ink, or None."""
        ink = cv2.dilate(blocked.astype(np.uint8), np.ones((33, 33), np.uint8)) > 0
        far = ~ink if (~ink).sum() > 400 else ~blocked & (cv2.dilate(blocked.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
        near = far & _around(hole, 96)
        if near.sum() < 200:
            return None
        pixels = image[near].astype(np.float32)
        colour = np.median(pixels, 0)
        if (np.abs(pixels - colour).max(1) < 1.5).mean() < .9:
            return None
        # A rule or a picture that the hole cuts through has to go on inside it.
        away = np.where(blocked[..., None], 0, image.astype(np.float32) - colour)
        away = np.take_along_axis(away, np.abs(away).argmax(2)[..., None], 2)[..., 0]
        beside = _around(hole, 3)
        for signed in (away, -away):
            for line in ((1, 25), (25, 1)):
                if (cv2.erode(signed, np.ones(line, np.uint8)) > 5)[beside | _around(hole, 14)].any():
                    return None
        return colour if (np.abs(away[beside]) > 60).sum() < 4 else None

    def _exact(self, image, hole, blocked):
        """Flat colours, straight gradients and rules, restored without a trace."""
        out, left = image.copy(), hole.copy()
        source, known = image.astype(np.float32), ~blocked
        reach = 2 * int(np.ceil(cv2.distanceTransform(hole.astype(np.uint8), cv2.DIST_L2, 3).max())) + 9
        near = cv2.dilate(hole.astype(np.uint8), np.ones((reach, reach), np.uint8))
        count, parts, boxes, _ = cv2.connectedComponentsWithStats(near)
        for n in range(1, count):
            x, y, w, h = boxes[n][:4]
            view = slice(y, y + h), slice(x, x + w)
            part = parts[view] == n
            ys, xs = np.nonzero(part & known[view])
            if len(ys) < 12:
                continue
            table = lambda a, b: np.stack([np.ones(len(a)), a / h - .5, b / w - .5], 1)
            colours = source[view][ys, xs]
            plane = np.linalg.lstsq(table(ys, xs), colours, rcond=None)[0]
            if np.abs(table(ys, xs) @ plane - colours).max() < 1:
                ys, xs = np.nonzero(part & left[view])
                out[view][ys, xs] = np.clip(np.round(table(ys, xs) @ plane), 0, 255)
                left[view][ys, xs] = False
        if left.any():
            value, sure = self._across(source, known, left)
            out[sure] = np.clip(np.round(value[sure]), 0, 255)
            left &= ~sure
        return out, left

    @staticmethod
    def _across(source, known, left):
        """Join equal colours on both sides of a gap, along rows and along columns."""
        ways = []
        for turn in (False, True):
            s, k = (source.transpose(1, 0, 2), known.T) if turn else (source, known)
            h, w = k.shape
            at = np.where(k, np.arange(w), -1)
            before = np.maximum.accumulate(at, 1)
            after = np.minimum.accumulate(np.where(k, at, w)[:, ::-1], 1)[:, ::-1]
            open_ = (before < 0) | (after >= w)
            rows = np.arange(h)[:, None]
            a, b = s[rows, np.maximum(before, 0)], s[rows, np.minimum(after, w - 1)]
            t = ((np.arange(w) - before) / np.maximum(after - before, 1))[..., None]
            gap = np.where(open_, 999, np.abs(a - b).max(2))
            value = a + (b - a) * t
            ways.append((value.transpose(1, 0, 2), gap.T) if turn else (value, gap))
        (row, row_gap), (column, column_gap) = ways
        paper = np.median(source[known], 0)
        # Where both ways are possible, a line runs through: it differs from the paper.
        stands_out = np.abs(row - paper).sum(2) >= np.abs(column - paper).sum(2)
        both = (row_gap <= 1) & (column_gap <= 1)
        use_row = np.where(both, stands_out, row_gap <= column_gap)
        value = np.where(use_row[..., None], row, column)
        return value.astype(np.float32), left & (np.minimum(row_gap, column_gap) <= 6)

    # Everything else --------------------------------------------------------------------------

    def _copied(self, source, hole, blocked):
        h, w = hole.shape
        depth = float(cv2.distanceTransform(cv2.copyMakeBorder(
            hole.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 3).max())
        grid, corner, jump = self._grid(source, blocked)
        clean = self._clean(source, hole, blocked, grid, corner)
        sigma, nearby = float(np.clip(3 * depth, 12, 64)), _around(hole, 2 * depth + 48)
        # Ripples beside the ink average out, so those pixels still tell the light, with less say.
        # Where the picture itself is far stronger than ripples, they are as good as any.
        dirty = float(np.clip(.25 + (_pattern(source @ GREY, clean, nearby) - 5) / 12, .25, 1))
        trust = np.where(blocked, 0, np.where(clean, 1, dirty)).astype(np.float32)
        base = self._smooth(source, trust, sigma)
        detail = source - base
        if clean.sum() < 50:
            return np.clip(np.round(self._grain(base, detail, ~blocked)), 0, 255)
        plain = clean
        rules, near = self._rules(source, base, hole, blocked, clean)
        if rules is not None:
            # Rules are carried on by themselves, then the paper is treated as if it had none.
            source, plain = source - rules, clean & ~near
            base = self._smooth(source, trust * ~near, sigma)
            detail = source - base
        odd = self._odd(source, plain, ~blocked if rules is None else ~blocked & ~near, hole, nearby)
        if odd is not None:
            trust, clean, plain = np.where(odd, 0, trust), clean & ~odd, plain & ~odd
            base = self._smooth(source, trust * (plain | ~clean), sigma)
            detail = source - base
        smooth = base
        streaks = self._streaks(detail, trust * (plain | ~clean), plain, depth)
        if streaks is not None:
            # What fades towards the middle of a letter is made up from copied streaks.
            strength = lambda where: float((streaks[where] ** 2).mean())
            fade = np.sqrt(max(0, 1 - strength(hole) / max(strength(clean), 1e-3)))
            base, detail, full = base + streaks, detail - streaks, detail - (1 - fade) * streaks
        else:
            full = detail
        spread = self._spread(detail @ GREY, clean)
        feature = np.dstack([full @ GREY, .5 * (full[..., 0] - full[..., 2]),
                             .25 * base.mean(2)]).astype(np.float32)
        # A strong pattern must line up, and hides the blocks of the compression.
        some = clean & nearby if (clean & nearby).sum() > 400 else clean
        coarse = cv2.GaussianBlur(feature[..., 0], (0, 0), 1.5)[some]
        if rules is None and streaks is None and spread < 1.8 and np.percentile(np.abs(coarse), 80) < 2.5 and \
                np.percentile(np.abs(cv2.blur(feature[..., 0], (13, 13))[some]), 80) < 1.6:
            out = base.copy()
            out[hole] += self._calm(detail, hole, plain)
            return np.clip(np.round(out), 0, 255)
        if np.percentile(np.abs(coarse), 80) > max(1.6 * spread, 6 * jump):
            grid = 1
        # The filling may hold no colour that the paper right beside it does not have.
        hue = lambda m: cv2.transform(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1), HUES)
        around = hue(source - smooth)
        usual = around[plain & nearby] if (plain & nearby).any() else around[plain]
        usual = 1.5 + spread + 4 * np.median(np.abs(usual - np.median(usual, 0)), 0).astype(np.float32)
        low, high = self._range(around, plain, usual)
        streaked = hue(streaks) if streaks is not None else 0
        limits = hue(full), low - streaked, high - streaked
        shifts = self._shifts(feature, hole, trust, clean, depth, grid, spread)
        # Areas should be as rough as what surrounds them, neither smoother nor busier.
        busy = [np.abs(feature[..., 0] - cv2.GaussianBlur(feature[..., 0], (0, 0), 1.5)), np.abs(feature[..., 0])]
        busy = self._smooth(np.dstack(busy), trust == 1, max(4, .5 * depth))
        field, g, strain = self._assign(feature, np.log(busy + .3 * spread), hole, trust, clean, depth, shifts, spread, limits)
        del feature, busy, limits, low, high    # Large, and memory is short on phones
        level = self._level(detail, full, hole, trust, clean, shifts, field, g)
        big = lambda m: np.repeat(np.repeat(m, g, 0), g, 1)[:h, :w]
        # Grain hides a clean cut. A strong pattern does not, so there the areas fade into each other.
        fade = 2 * int(np.clip(1.5 * np.log2(max(strain, 1)), 0, 4)) + 1
        value, share = self._gather(full, clean, hole, shifts, big(field), fade)
        level = big(level)
        value += (cv2.blur(level, (fade, fade)) if fade > 1 else level)[hole]
        out = base.copy()
        out[hole] += value
        poor = share < .05
        if poor.any():
            out[hole] = np.where(poor[:, None], self._grain(base + level, detail, clean)[hole], out[hole])
        # What still differs from the surroundings gives way to plain paper with its grain.
        low, high = self._range(around, plain, 1.5 * usual)
        seen = hue(np.where(hole[..., None], out, np.where(trust[..., None] > 0, source, smooth)) - smooth)
        wrong = hole & (np.maximum(low - seen, seen - high).max(2) > 0)
        if wrong.any():
            wrong = hole & (cv2.dilate(wrong.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
            out[wrong] = self._plain(out, smooth, detail, hole, wrong, plain)[wrong]
        return np.clip(np.round(out if rules is None else out + rules), 0, 255)

    @staticmethod
    def _calm(detail, hole, good):
        """Grain for even paper. No two places on it differ enough for a seam to show, so each
        pixel takes the nearest clean place along whole blocks of the compression."""
        h, w = hole.shape
        ys, xs = np.nonzero(hole)
        out, left = np.zeros((len(ys), 3), np.float32), np.arange(len(ys))
        for k in range(1, max(h, w) // 8 + 1):
            for dy, dx in ((8 * k, 0), (-8 * k, 0), (0, 8 * k), (0, -8 * k)):
                y, x = ys[left] + dy, xs[left] + dx
                fine = (y >= 0) & (y < h) & (x >= 0) & (x < w)
                fine[fine] = good[y[fine], x[fine]]
                out[left[fine]] = detail[y[fine], x[fine]]
                left = left[~fine]
            if not len(left):
                return out
        spare = np.argwhere(good)              # Made up from any clean pixels
        spare = spare[np.random.default_rng(7).integers(0, len(spare), len(left))]
        out[left] = detail[spare[:, 0], spare[:, 1]]
        return out

    @staticmethod
    def _odd(source, clean, seen, hole, nearby):
        """Specks, stamps and coloured things on otherwise even paper, or None."""
        h, w = hole.shape
        good = seen & _around(hole, 14)
        if good.sum() < 400:
            return None
        xs, ys = np.nonzero(good.T)            # From left to right
        pick = np.linspace(0, len(ys) - 1, min(len(ys), 6000)).astype(int)
        ys, xs = ys[pick], xs[pick]
        soft = cv2.blur(source, (3, 3))
        # The paper is a smooth bowl through what lies around the hole. A few turns drop what sticks out.
        terms = lambda y, x: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
        scale = np.float32(max(h, w))
        A, B = terms(ys / scale, xs / scale).astype(np.float64), soft[ys, xs].astype(np.float64)
        weight = 1 / (1 + (np.abs(B - np.median(B, 0)).max(1) / 12) ** 2)
        for _ in range(6):
            fit = np.linalg.lstsq(A * weight[:, None], B * weight[:, None], rcond=None)[0]
            off = np.abs(B - A @ fit).max(1)
            usual = float(np.median(off))
            weight = 1 / (1 + (off / (3 * usual + 1)) ** 2)
        limit = max(14, 7 * usual)
        if limit > 50:
            return None                        # Among strong patterns nothing is odd
        fits = A[off < limit] @ fit
        if len(fits) < .6 * len(off):
            return None
        y, x = np.mgrid[:h, :w].astype(np.float32) / scale
        paper = np.clip(terms(y, x) @ fit.astype(np.float32), fits.min(0) - 4, fits.max(0) + 4)
        odd = (np.abs(soft - paper).max(2) > limit) & seen
        some = odd[good].any() or (odd & nearby).any()
        # Large areas that the hole reaches into belong to the surface: the dark side of a shadow, a photo.
        solid = cv2.morphologyEx(odd.astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
        thin = odd
        if solid.any():
            count, names = cv2.connectedComponents(cv2.dilate(solid, np.ones((21, 21), np.uint8)))
            part = _around(hole, 5) & odd & (names > 0)
            touch = np.zeros(count, bool)
            touch[names[part]] = True
            odd, thin = odd & ~touch[names], odd & (names == 0)
        # Lines and dots all over are the pattern of the paper.
        parts = [thin[y, x].mean() for y, x in zip(np.array_split(ys, 8), np.array_split(xs, 8))]
        if not some or not odd.any() or np.median(parts) > .05 or (clean & ~odd).sum() < min(400, hole.sum()):
            return None
        return (cv2.dilate(odd.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~hole

    @staticmethod
    def _range(value, good, room):
        """The lowest and highest value of the good pixels nearest to each pixel."""
        h, w = good.shape
        s = 4
        H, W = -(-h // s), -(-w // s)
        lows, highs = np.where(good[..., None], value, 1e6), np.where(good[..., None], value, -1e6)
        cut = lambda m, fill, op: op(op(cv2.copyMakeBorder(
            m.astype(np.float32), 0, H * s - h, 0, W * s - w, cv2.BORDER_CONSTANT, value=(fill,) * 3
        ).reshape(H, s, W, s, 3), 3), 1)
        low, high = cut(lows, 1e6, np.min), cut(highs, -1e6, np.max)
        step = 3
        wide = np.ones((13, 13), np.uint8)
        low, high = cv2.erode(low, wide), cv2.dilate(high, wide)
        empty = low[..., 0] > 1e5
        while empty.any() and not empty.all():
            near = np.ones((step, step), np.uint8)
            step += 2                          # Larger steps deep inside a large hole
            low = np.where(empty[..., None], cv2.erode(low, near), low)
            high = np.where(empty[..., None], cv2.dilate(high, near), high)
            empty = low[..., 0] > 1e5
        room = room + .25 * (high - low)
        grow = lambda m: cv2.resize(m, (W * s, H * s), interpolation=cv2.INTER_LINEAR)[:h, :w]
        return grow(low - room), grow(high + room)

    @staticmethod
    def _plain(out, smooth, detail, hole, wrong, clean):
        """Paper without any marks, for the places given: the light around them and the finest grain."""
        fine = detail - cv2.GaussianBlur(detail, (0, 0), 2)
        calm = (cv2.erode(clean.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        known = ((hole | clean) & ~wrong).astype(np.float32)
        paper = smooth + TextureInpainter._smooth(out - smooth, known, 4)
        ys, xs = np.nonzero(wrong)
        value = TextureInpainter._grain(paper, fine, calm if calm.any() else clean)
        # Real grain from one place nearby where that can be had, else made up.
        best, h, w = None, *hole.shape
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        for k in range(1, 40):
            for dy, dx in ((0, 8 * k), (0, -8 * k), (8 * k, 0), (-8 * k, 0)):
                if y0 + dy < 0 or x0 + dx < 0 or y1 + dy >= h or x1 + dx >= w:
                    continue
                share = calm[ys + dy, xs + dx].mean()
                if best is None or share > best[0]:
                    best = share, dy, dx
            if best and best[0] > .98:
                break
        if best:
            y, x = ys + best[1], xs + best[2]
            take = calm[y, x]
            value[ys[take], xs[take]] = (paper[ys, xs] + fine[y, x])[take]
        return value

    @staticmethod
    def _gather(full, clean, hole, shifts, field, fade):
        """The pixels that the shifts point to, and how much of each was there to copy."""
        h, w = hole.shape
        ys, xs = np.nonzero(hole)

        def taken(k, y, x):
            y, x = y + shifts[k][..., 0], x + shifts[k][..., 1]
            fine = (y >= 0) & (y < h) & (x >= 0) & (x < w)
            y, x = np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)
            return full[y, x], fine & clean[y, x]
        if fade == 1:
            value, fine = taken(field[hole], ys, xs)
            return value, fine.astype(np.float32)
        value, share = np.zeros((len(ys), 3), np.float32), np.zeros(len(ys), np.float32)
        for k in np.unique(field[hole]):
            part = cv2.blur((field == k).astype(np.float32), (fade, fade))[hole]
            on = np.flatnonzero(part > .001)
            pixels, fine = taken(k, ys[on], xs[on])
            part = part[on] * fine
            value[on] += pixels * part[:, None]
            share[on] += part
        return value / np.maximum(share, 1e-3)[:, None], share

    @staticmethod
    def _level(detail, full, hole, trust, clean, shifts, field, g):
        """Slow change of brightness that lets copied areas meet each other and the page evenly."""
        h, w = hole.shape
        H, W = field.shape
        sigma = max(1., .8 * g)
        seen = cv2.GaussianBlur(clean.astype(np.float32), (0, 0), sigma)
        soft = cv2.GaussianBlur(full * clean[..., None], (0, 0), sigma) / np.maximum(seen, 1e-3)[..., None]
        near = cv2.GaussianBlur(trust, (0, 0), sigma)
        here = cv2.GaussianBlur(detail * trust[..., None], (0, 0), sigma) / np.maximum(near, 1e-3)[..., None]
        gap = cv2.dilate(hole.astype(np.uint8), np.ones((g, g), np.uint8), anchor=(0, 0),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)[::g, ::g]
        y, x = np.mgrid[0:H, 0:W] * g

        def taken(labels):
            """What a label would bring to each cell, and whether it can."""
            ty, tx = y + shifts[labels][..., 0], x + shifts[labels][..., 1]
            fine = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
            ty, tx = np.clip(ty, 0, h - 1), np.clip(tx, 0, w - 1)
            fine &= seen[ty, tx] > .3
            return np.where(fine[..., None], soft[ty, tx], 0), fine
        copy, valid = taken(field)
        area = (cv2.dilate(gap, np.ones((2 * (4 // g) + 1,) * 2, np.uint8)) > 0) & (valid | (gap > 0))
        pull = np.where(area & (gap == 0), trust[::g, ::g] * .4, 0).astype(np.float32)
        right = (here[::g, ::g] - copy) * pull[..., None]
        for axis in (0, 1):                    # Steps where two areas meet
            a = tuple(slice(None, -1) if k == axis else slice(None) for k in (0, 1))
            b = tuple(slice(1, None) if k == axis else slice(None) for k in (0, 1))
            other = field.copy()
            other[a], last = field[b], field.copy()
            last[b] = field[a]
            ahead, ok = taken(other)
            behind, ok2 = taken(last)
            meet = area[a] & area[b] & ((field[a] != field[b]) | (valid[a] != valid[b])) & (ok[a] | ~valid[b]) & (ok2[b] | ~valid[a])
            step = np.where(meet[..., None], (copy[a] + behind[b] - ahead[a] - copy[b]) / 2, 0)
            right[a] -= step
            right[b] += step
        level = np.zeros_like(right)
        for _ in range(5):
            level = _relax(level, right, pull, area.astype(np.float32))
        return level

    def _rules(self, source, base, hole, blocked, clean):
        """Straight thin lines, carried on through the gaps. Returns (their ink, where) or None."""
        known = ~blocked
        h, w = hole.shape
        page = np.where(known[..., None], source, base)
        page = cv2.medianBlur(np.clip(np.round(page), 0, 255).astype(np.uint8), 15).astype(np.float32)
        page = self._smooth(page, known, 2.)
        detail = source - page
        grey = detail @ GREY
        spread = self._spread(grey, clean)
        # Ripples around compressed letters look like marks, but are far weaker than the ink.
        ripple = .25 * float(np.percentile(np.abs(grey[hole]), 75))
        limit = max(5, 3 * spread)
        size = np.where(known, np.abs(grey), 0)
        limit = np.maximum(np.where(clean, limit, max(limit, ripple)), .25 * cv2.dilate(size, np.ones((9, 9), np.uint8)))
        marks = (size > limit).astype(np.uint8)
        nothing = None, None
        if marks.sum() < 30 or marks.sum() > .25 * known.sum():
            return nothing
        span = max(40, min(h, w) // 5)
        votes = int(max(span, 1.5 * marks.mean() * max(h, w)))
        found = cv2.HoughLines(marks, 1, np.pi / 360, votes)
        if found is None:
            return nothing
        left, total, near = detail.copy(), np.zeros_like(detail), np.zeros((h, w), bool)
        rows, cols = np.nonzero(marks)
        free = np.ones(len(rows), bool)
        reach, done, tries = 9, 0, 0
        for rho, theta in found[:200, 0, :2].astype(float):
            tries += 1
            if tries > 30 + 4 * done:          # Streaks everywhere are a texture, not rules
                break
            across = np.array([np.cos(theta), np.sin(theta)])
            along, middle = np.array([-across[1], across[0]]), across * rho
            middle = middle + along * float((np.array([w / 2, h / 2]) - middle) @ along)
            px, py = cols[free], rows[free]
            for room in (3, 2, 1.5):           # Fit the line to its marks
                across = np.array([-along[1], along[0]])
                t, d = (px - middle[0]) * along[0] + (py - middle[1]) * along[1], \
                    (px - middle[0]) * across[0] + (py - middle[1]) * across[1]
                on = np.abs(d) < room
                if on.sum() < .6 * span:
                    break
                slope, shift = np.polyfit(t[on], d[on], 1)
                middle = middle + across * shift
                along = along + across * slope
                along /= np.hypot(*along)
            else:
                away = np.abs((px - middle[0]) * -along[1] + (py - middle[1]) * along[0])
                if (away < 2.5).sum() < 2.5 * ((away > 2.5) & (away < 5)).sum():
                    continue                   # One of many streaks, or not a line at all
                for axis in (0, 1):            # Level rules need no resampling
                    if abs(along[1 - axis]) * max(h, w) < .7:
                        along = np.eye(2)[axis] * np.sign(along[axis])
                        middle = np.round(middle)
                across = np.array([-along[1], along[0]])
                ends = sorted(((np.array([0, w - 1.]) if along[0] else np.array([-1e9, 1e9])) - middle[0]) /
                              (along[0] or 1)), \
                    sorted(((np.array([0, h - 1.]) if along[1] else np.array([-1e9, 1e9])) - middle[1]) /
                           (along[1] or 1))
                start, stop = np.ceil(max(e[0] for e in ends)), np.floor(min(e[1] for e in ends))
                size = int(stop - start) + 1
                if size < span:
                    continue
                corner = middle + along * start - across * reach
                m = np.float32([[along[0], across[0], corner[0]], [along[1], across[1], corner[1]]])
                look = lambda im, how: cv2.warpAffine(im, m, (size, 2 * reach + 1), flags=how | cv2.WARP_INVERSE_MAP,
                                                      borderMode=cv2.BORDER_REPLICATE)
                strip = look(left, cv2.INTER_LINEAR)
                seen = look(clean.astype(np.uint8), cv2.INTER_NEAREST) > 0
                best = seen
                seen = look(known.astype(np.uint8), cv2.INTER_NEAREST) > 0
                tone = strip @ GREY
                profile = np.array([np.median(v[s]) if s.sum() > 8 else 0 for v, s in zip(tone, seen)])
                peak = int(np.abs(profile[reach-2:reach+3]).argmax()) + reach - 2
                # A crease also has another shade on either side. Only the line itself counts.
                slope = (np.arange(2 * reach + 1) - peak + 6) / 12
                sides = [slice(peak - 7, peak - 4), slice(peak + 5, peak + 8)]
                bridge = lambda v: v[sides[0]].mean(0) * (1 - slope).reshape(-1, *[1] * (v.ndim - 1)) \
                    + v[sides[1]].mean(0) * slope.reshape(-1, *[1] * (v.ndim - 1))
                profile = profile - bridge(profile)
                strip = strip - bridge(strip).astype(np.float32)
                tone = strip @ GREY
                height = profile[peak]
                if abs(height) < max(4, 1.5 * spread):
                    continue
                faint = np.abs(profile) < max(.08 * abs(height), .4 * spread)
                a = peak - next((k for k in range(1, peak + 1) if faint[peak - k]), 99)
                b = peak + next((k for k in range(1, 2 * reach + 1 - peak) if faint[peak + k]), 99)
                if a < 0 or b > 2 * reach or b - a > 12:     # An edge or a wide band, not a rule
                    continue
                present = (tone[peak] / height > .4) & seen[peak]
                if present.sum() < 24:
                    continue
                where = np.flatnonzero(present)
                inside = np.zeros(size, bool)
                inside[where[0]:where[-1] + 1] = True
                if inside.sum() < span or present[inside].sum() < .8 * seen[peak][inside].sum():
                    continue                   # Dashes are left to copying
                # Where something crosses, the rule is as unknown as under a letter.
                beside = np.abs(tone[[max(a - 1, 0), min(b + 1, 2 * reach)]]).max(0) > max(5, 4 * spread)
                fine = inside & ~(np.convolve(beside, np.ones(5), "same") > 0)
                weight = np.where(seen & fine, np.where(best, 1, .1), 0).astype(np.float32)
                weight[:, ~inside] = 0
                if weight[peak].sum() < 3:
                    continue
                ink = self._lengthwise(strip, weight)
                ink[:a + 1] = ink[b:] = 0
                gate = inside.astype(np.float32)
                if where[0] < 4:               # Runs off the picture
                    gate[:where[0]] = 1
                if where[-1] > size - 5:
                    gate[where[-1]:] = 1
                ink *= gate[None, :, None]
                # Only the strip around the line changes.
                corners = np.stack([corner, corner + along * size, corner + across * 2 * reach,
                                    corner + along * size + across * 2 * reach])
                x0, y0 = np.clip(np.floor(corners.min(0)).astype(int) - 1, 0, (w, h))
                x1, y1 = np.clip(np.ceil(corners.max(0)).astype(int) + 2, 0, (w, h))
                view = slice(y0, y1), slice(x0, x1)
                y, x = np.mgrid[view].astype(np.float32)
                x, y = x - np.float32(corner[0]), y - np.float32(corner[1])
                t, d = (x * np.float32(v[0]) + y * np.float32(v[1]) for v in (along, across))
                part = cv2.remap(ink, t, d, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                left[view] -= part
                total[view] += part
                near[view] |= np.abs(d - peak) < (b - a) / 2 + 1
                free &= np.abs((cols - corner[0]) * across[0] + (rows - corner[1]) * across[1] - peak) > (b - a) / 2 + 1
                done += 1
        return (total, near) if done else nothing

    @staticmethod
    def _streaks(detail, trust, clean, depth):
        """Wood grain, brushed metal and the like, drawn through the holes along their direction."""
        h, w = clean.shape
        grey = cv2.GaussianBlur(np.where(clean, detail @ GREY, 0), (0, 0), 1.)
        inner = cv2.erode(clean.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if inner.sum() < 500:
            return None
        gx, gy = (cv2.Sobel(grey, cv2.CV_32F, a, 1 - a)[inner] for a in (1, 0))
        xx, yy, xy = float(gx @ gx), float(gy @ gy), float(gx @ gy)
        if np.hypot(xx - yy, 2 * xy) < .3 * (xx + yy):
            return None
        turn = .5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
        # Streaks have to outlast a letter, or drawing them on would be an invention.
        far = 2 * depth + 8

        def likeness(angle):
            dx, dy = round(far * np.cos(angle)), round(far * np.sin(angle))
            a = slice(max(0, -dy), h - max(0, dy)), slice(max(0, -dx), w - max(0, dx))
            b = slice(max(0, dy), h - max(0, -dy)), slice(max(0, dx), w - max(0, -dx))
            both = inner[a] & inner[b]
            if both.sum() < 300:
                return 0.
            one, two = grey[a][both], grey[b][both]
            return float((one * two).mean() / np.sqrt((one ** 2).mean() * (two ** 2).mean() + 1e-6))
        like, turn = max((likeness(turn + d), turn + d) for d in np.radians((-3, -1.5, 0, 1.5, 3)))
        if like < .3:
            return None
        turn = (turn + np.pi / 2) % np.pi - np.pi / 2
        upright = abs(turn) > np.pi / 4
        level = abs(turn - upright * np.sign(turn) * np.pi / 2) < .012
        field, weight = detail * trust[..., None], trust
        if not level:
            # Just large enough for the turned area. A line of text is long and thin, so a square
            # would be many times larger.
            c, s = abs(np.cos(turn)), abs(np.sin(turn))
            wide, tall = int(w * c + h * s) + 4, int(w * s + h * c) + 4
            m = cv2.getRotationMatrix2D((w / 2, h / 2), np.degrees(turn), 1)
            m[:, 2] += wide / 2 - w / 2, tall / 2 - h / 2
            field, weight = (cv2.warpAffine(v, m, (wide, tall)) for v in (field, weight))
        flip = level and upright
        across = (1, 5) if flip else (5, 1)
        field, weight = (cv2.GaussianBlur(v, across[::-1], .7, borderType=cv2.BORDER_CONSTANT) for v in (field, weight))
        out, sure = np.zeros_like(field), np.zeros(weight.shape, np.float32)
        sigma = 3.
        while sigma < 6 * depth + 12:
            blur = lambda v: _along(v, sigma, flip)
            seen = blur(weight)
            share = np.clip(seen * 2.5, 0, 1) * (1 - sure)
            out += blur(field) * (share / np.maximum(seen, 1e-3))[..., None]
            sure += share
            sigma *= 2
        return out if level else cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    @staticmethod
    def _lengthwise(strip, weight):
        """Average a rule along its length only, the nearest known part first."""
        out, sure = np.zeros_like(strip), np.zeros(weight.shape, np.float32)
        sigma = 4.
        while True:
            blur = lambda m: _along(m, sigma)
            seen = blur(weight)
            share = np.clip(seen * 3, 0, 1) * (1 - sure)
            out += blur(strip * weight[..., None]) * (share / np.maximum(seen, 1e-6))[..., None]
            sure += share
            if sigma > strip.shape[1] / 2:
                break
            sigma *= 2
        return out / np.maximum(sure, 1e-3)[..., None]

    @staticmethod
    def _smooth(source, known, sigma):
        """Known colours spread inwards. Narrow kernels win where they see enough."""
        known = known.astype(np.float32)
        result, weight = np.zeros_like(source), np.zeros(source.shape[:2], np.float32)
        while True:
            seen = wide_blur(known, sigma)
            share = np.clip(seen * 3, 0, 1) * (1 - weight)
            result += wide_blur(source * known[..., None], sigma) * (share / np.maximum(seen, 1e-6))[..., None]
            weight += share
            if weight.min() > .99 or sigma > max(known.shape) / 3:
                break
            sigma *= 2
        result /= np.maximum(weight, 1e-3)[..., None]
        rest = weight < 1e-3
        if rest.any():
            result[rest] = source[known > 0].mean(0) if known.any() else source.mean((0, 1))
        return result

    @staticmethod
    def _grid(source, blocked):
        """Block size of JPEG compression that shows, or 1, and where its blocks begin."""
        grey = source.mean(2)
        start, jumps = [], []
        for axis in (0, 1):
            g, b = (grey, blocked) if axis else (grey.T, blocked.T)
            if g.shape[1] < 48:
                return 1, (0, 0), 0.
            # A jump that its two neighbours do not share is a block edge.
            step = np.abs(np.diff(g, axis=1))
            jump = step[:, 1:-1] - (step[:, :-2] + step[:, 2:]) / 2
            fine = ~(b[:, 1:-2] | b[:, 2:-1])
            jump = np.clip(jump, -8, 8) * fine
            columns = jump.sum(0) / np.maximum(fine.sum(0), 1)
            phase = np.array([np.median(columns[k::8]) for k in range(8)])
            best = int(phase.argmax())
            rest = np.delete(phase, best)
            if phase[best] < rest.max() + 3 * rest.std() + .02:
                return 1, (0, 0), 0.
            start.append((best + 2) % 8)
            jumps.append(phase[best] - rest.mean())
        return 8, tuple(start), max(jumps)

    @staticmethod
    def _clean(source, hole, blocked, grid, corner):
        """Pixels good enough to copy: away from ink, whose compression ripples spread."""
        top, left = corner
        ink = blocked.astype(np.uint8)
        wide = cv2.dilate(ink, np.ones((5, 5), np.uint8))
        if grid > 1:
            h, w = ink.shape
            full = cv2.copyMakeBorder(ink, (8 - top) % 8, 8, (8 - left) % 8, 8, cv2.BORDER_CONSTANT)
            full = full[:full.shape[0] // 8 * 8, :full.shape[1] // 8 * 8]
            blocks = full.reshape(full.shape[0] // 8, 8, -1, 8).max((1, 3))
            full = np.repeat(np.repeat(blocks, 8, 0), 8, 1)
            wide |= full[(8 - top) % 8:, (8 - left) % 8:][:h, :w]
        else:
            grey = source @ GREY
            rough = np.abs(grey - cv2.blur(grey, (3, 3)))
            far = cv2.dilate(ink, np.ones((19, 19), np.uint8))
            beside, beyond = (far > wide), (cv2.dilate(far, np.ones((19, 19), np.uint8)) > far)
            if beside.any() and beyond.any() and rough[beside].mean() > 1.2 * rough[beyond].mean() + .05:
                wide = cv2.dilate(ink, np.ones((17, 17), np.uint8))
        for test in (wide, cv2.dilate(ink, np.ones((3, 3), np.uint8)), ink):
            clean = test == 0
            if clean.sum() > max(400, 1.5 * hole.sum()):
                return clean
        return ~blocked

    def _shifts(self, feature, hole, trust, clean, depth, grid, noise):
        """Shifts under which the surroundings of the hole look like themselves."""
        h, w = hole.shape
        s = 1
        while depth / s > 14 and min(h, w) / s > 120:
            s *= 2
        size = int(min(np.clip(3 * depth / s, 16, 40), max(16, min(h, w) / s / 5))) // 2 * 2
        small = lambda m: cv2.resize(m.astype(np.float32), (w // s, h // s), interpolation=cv2.INTER_AREA) \
            if s > 1 else m.astype(np.float32)
        grey, gap, known = small(feature[..., 0]), small(hole), small(trust > 0)
        dirty = 1 - small(clean)
        near, trust = trust, np.where(known > .9, small(trust), 0).astype(np.float32)
        light = small(4 * feature[..., 2])
        H, W = grey.shape
        size = min(size, H, W)
        lattice = max(1, grid // s)
        # Tiles along the hole. Shifts are shared, so a sample of them is enough.
        step = size
        spots = [(min(y, H - size), min(x, W - size)) for y in range(0, H, step) for x in range(0, W, step)]
        spots = sorted({(y, x) for y, x in spots if (gap[y:y+size, x:x+size] > .5).sum() > 4})
        most = 32
        if len(spots) > most:
            spots = [spots[i] for i in np.linspace(0, len(spots) - 1, most).astype(int)]
        reach = max(5 * size, int(2.5 * depth / s) + size)
        tall = max(5 * size // 2, int(2.5 * depth / s) + size)
        far = int(np.ceil((2 * depth + 6) / 8)) * 8
        foul = (~clean).astype(np.float32)

        def look(spot):
            y, x = spot
            y0, x0 = max(0, y - tall), max(0, x - reach)
            y1, x1 = min(H, y + size + tall), min(W, x + size + reach)
            y0, x0 = y - (y - y0) // lattice * lattice, x - (x - x0) // lattice * lattice
            area, soil = grey[y0:y1, x0:x1], dirty[y0:y1, x0:x1]
            cut = slice(y, y + size), slice(x, x + size)
            need = (gap[cut] > .5).astype(np.float32)
            known, want = trust[cut], grey[cut]
            bad = cv2.matchTemplate(soil, need, cv2.TM_CCORR) / max(need.sum(), 1)
            total = float(known.sum())
            cost = np.zeros_like(bad)
            if total > 8:
                cost = (cv2.matchTemplate(area * area, known, cv2.TM_CCORR)
                        - 2 * cv2.matchTemplate(area, want * known, cv2.TM_CCORR)
                        + float((want * want * known).sum())) / total
                cost += cv2.matchTemplate(soil, known, cv2.TM_CCORR) / total * 2 * noise ** 2
            # Prefer places of the same brightness. Deep inside a large hole there is nothing else to go by.
            other = cv2.matchTemplate(light[y0:y1, x0:x1], light[cut], cv2.TM_SQDIFF) / size ** 2
            cost = (cost + (.1 if total > 8 else 1) * other) / (2 * noise ** 2 + .1) + np.where(bad > .6, np.inf, 1.5 * bad)
            cost = cost[::lattice, ::lattice]
            found, edge = [], []
            # Along an edge or a stripe the surroundings go on unchanged.
            solid = cv2.erode((known > .2).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            if solid.sum() > 20:
                gx, gy = cv2.Sobel(want, cv2.CV_32F, 1, 0)[solid], cv2.Sobel(want, cv2.CV_32F, 0, 1)[solid]
                xx, yy, xy = float(gx @ gx), float(gy @ gy), float(gx @ gy)
                if np.hypot(xx - yy, 2 * xy) > .6 * (xx + yy) and xx + yy > 40 * noise ** 2 * solid.sum():
                    turn = .5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
                    edge = [(round(k * far * np.sin(turn)), round(k * far * np.cos(turn)))
                            for k in (-2, -1.4, -1, 1, 1.4, 2)]
            for _ in range(5):
                k = int(cost.argmin())
                a, b = divmod(k, cost.shape[1])
                if not np.isfinite(cost[a, b]):
                    break
                found.append(((y0 + a * lattice - y) * s, (x0 + b * lattice - x) * s))
                r = max(1, 4 // lattice)
                cost[max(0, a - r):a + r + 1, max(0, b - r):b + r + 1] = np.inf
            if s > 1:
                found = [exact(spot, move) for move in found[:3]] + found[3:]
            return found + edge

        def exact(spot, move):
            """The best shift nearby, on the full picture."""
            y, x = spot[0] * s, spot[1] * s
            cut = slice(y, y + size * s), slice(x, x + size * s)
            b, a = np.clip(y + move[0], s, h - size * s - s), np.clip(x + move[1], s, w - size * s - s)
            if a < s or b < s:
                return move
            known = near[cut]
            area = feature[b - s:b + size * s + s, a - s:a + size * s + s, 0]
            cost = (cv2.matchTemplate(area * area, known, cv2.TM_CCORR)
                    - 2 * cv2.matchTemplate(area, feature[cut][..., 0] * known, cv2.TM_CCORR))
            cost += cv2.matchTemplate(foul[b - s:b + size * s + s, a - s:a + size * s + s], known,
                                      cv2.TM_CCORR) * 2 * noise ** 2
            py, px = divmod(int(cost.argmin()), cost.shape[1])
            return int(b - s + py - y), int(a - s + px - x)

        if sys.platform == "emscripten" or len(spots) < 4:      # Browsers give Python one thread
            found = [look(spot) for spot in spots]
        else:
            with ThreadPoolExecutor(4) as pool:
                found = list(pool.map(look, spots))
        every = list(dict.fromkeys(shift for rank in range(11) for part in found
                                   for shift in part[rank:rank + 1] if shift != (0, 0)))
        every = every[:72]
        # Simple moves in case the search saw too little.
        for k in (.5, .75, 1, 2, 3, 5, 8, 13, 21) if depth > 40 else (1, 2, 3, 5, 8, 13, 21):
            move = int(k * far) // 8 * 8
            every += [(0, move), (0, -move)] * (move < w) + [(move, 0), (-move, 0)] * (move < h)
        return np.array(list(dict.fromkeys(every)))

    @staticmethod
    def _spread(grey, clean):
        """Strength of the finest grain, without the pattern it lies on."""
        fine = (grey - cv2.blur(grey, (3, 3)))[clean] * 1.06
        return max(.3, 1.4826 * float(np.median(np.abs(fine))))

    def _assign(self, feature, busy, hole, trust, clean, depth, shifts, spread, limits):
        """Give each pixel the shift that suits its surroundings and its neighbours best."""
        h, w = hole.shape
        g = 1 if depth < 2.5 else 2
        while (h // g) * (w // g) > 260000:
            g *= 2
        soft = cv2.GaussianBlur(feature, (0, 0), .35 * g) if g > 1 else feature
        block = np.ones((g, g), np.uint8)
        # A cell is usable when all its pixels are, and needs filling when any is missing.
        whole = lambda m, op: op(m.astype(np.uint8), block, anchor=(0, 0),
                                 borderType=cv2.BORDER_CONSTANT, borderValue=int(op is cv2.erode))
        full = whole(hole, cv2.dilate)[::g, ::g] > 0
        usable = whole(clean, cv2.erode).astype(np.float32)
        sigma = float(np.clip(.6 * depth / g, 1.5, 8))
        # Only the part around the hole is compared, but pixels come from everywhere.
        ys, xs = np.flatnonzero(full.any(1)), np.flatnonzero(full.any(0))
        rim = int(3 * sigma)
        box = slice(max(0, ys[0] - rim), ys[-1] + rim + 1), slice(max(0, xs[0] - rim), xs[-1] + rim + 1)
        top, left = box[0].start * g, box[1].start * g
        gap = full[box]
        now = soft[::g, ::g][box].copy()
        H, W = gap.shape
        trust = (trust[::g, ::g] * (whole(trust == 0, cv2.dilate)[::g, ::g] == 0))[box]
        cells = np.nonzero(gap)
        noise = 2 * spread ** 2 + .1
        choice = np.arange(len(shifts))
        rows, cols = cells[0] * g + top, cells[1] * g + left
        rough = busy[rows, cols]
        colour, low, high = limits[0], limits[1][rows, cols], limits[2][rows, cols]
        known = colour[clean]
        strange = bool((known.min(0) < low.max(0)).any() or (known.max(0) > high.min(0)).any())

        def costs(choice, weight):
            near = cv2.GaussianBlur(weight, (0, 0), sigma) + 1e-4
            table = np.empty((len(choice), len(cells[0])), np.float32)
            for n, k in enumerate(choice):
                dy, dx = (int(v) for v in shifts[k])
                dy, dx = dy + top, dx + left
                a, b = max(0, -(dy // g)), min(H, (h - 1 - dy) // g + 1)
                c, d = max(0, -(dx // g)), min(W, (w - 1 - dx) // g + 1)
                miss = np.full((H, W), 4., np.float32)
                ok = np.zeros((H, W), np.float32)
                if a < b and c < d:
                    pick = slice(a * g + dy, (b - 1) * g + dy + 1, g), slice(c * g + dx, (d - 1) * g + dx + 1, g)
                    away = now[a:b, c:d] - soft[pick]
                    away = cv2.transform(away * away, np.float32([[1, 1, 1]])) / noise
                    ok[a:b, c:d] = usable[pick]
                    miss[a:b, c:d] = np.where(ok[a:b, c:d] > 0, np.minimum(away, 150), 4)
                table[n] = (cv2.GaussianBlur(miss * weight, (0, 0), sigma) / near)[cells]
                table[n][ok[cells] == 0] = 1e6
                y, x = np.clip(cells[0] * g + dy, 0, h - 1), np.clip(cells[1] * g + dx, 0, w - 1)
                table[n] += 1.5 * np.abs(busy[y, x] - rough).sum(1)
                if strange:
                    seen = colour[y, x]
                    over = np.maximum(np.maximum(low - seen, seen - high), 0).max(1)
                    table[n] += np.minimum(4 * over, 60)
            return table

        def settle(table, choice, rounds):
            nonlocal strain
            best = table.argmin(0)
            # Where nothing fits well, larger areas are better than a patchwork of near misses.
            strain = 1 + float(np.median(table.min(0)))
            field = np.zeros((H, W), np.int32)
            for r in range(rounds):
                force = .6 * strain * min(1, (r + 1) / 3)
                field[cells] = best + 1
                total = np.empty_like(table)
                for n in range(len(choice)):
                    same = (field == n + 1).astype(np.float32)
                    total[n] = table[n] - force * 2 * cv2.blur(same, (5, 5))[cells]
                best = total.argmin(0)
            return best

        weight, strain = trust, 1.
        table = costs(choice, weight)
        best = settle(table, choice, 3)
        for turn in range(2 if depth < 16 * g else 4):
            use = np.bincount(best, minlength=len(choice))
            keep = np.argsort(-use, kind="stable")[:max(8, min(32, int((use > 0).sum())))]
            choice = choice[keep]
            best = np.argsort(keep, kind="stable")[np.searchsorted(np.sort(keep), best)] \
                if np.isin(best, keep).all() else table[keep].argmin(0)
            move = shifts[choice[best]]
            y = np.clip(rows + move[:, 0], 0, h - 1)
            x = np.clip(cols + move[:, 1], 0, w - 1)
            now[..., :2][cells] = soft[y, x, :2]
            weight = trust.copy()
            weight[cells] = .35
            table = costs(choice, weight)
            best = settle(table, choice, min(4, 3 + turn))
        field = np.zeros(full.shape, np.int32)
        field[full] = choice[best]
        # The rim takes the shift of the nearest removed pixel.
        _, zone = cv2.distanceTransformWithLabels((~full).astype(np.uint8), cv2.DIST_L2, 5,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
        names = np.zeros(int(zone.max()) + 1, np.int32)
        names[zone[full]] = field[full]
        return names[zone], g, strain

    @staticmethod
    def _grain(base, detail, good):
        """Plain noise as strong as the paper's, when there is nothing clean to copy."""
        rng = np.random.default_rng(7)
        field = cv2.GaussianBlur(rng.normal(size=base.shape[:2]).astype(np.float32), (0, 0), .6)
        deviation = 1.4826 * np.median(np.abs(detail[good]), 0) if good.any() else np.zeros(3)
        return (base + (field / max(field.std(), 1e-6))[..., None] * deviation).astype(np.float32)
