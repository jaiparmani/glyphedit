"""Find photographs, drawings and logos on a scanned page, away from its text."""
import cv2
import numpy as np


class ContrastRegions:
    """Looks for areas that are neither plain paper nor recognised text."""
    name = "contrast"

    def find(self, image, lines):
        """Return [(quad, confidence, kind)]. `lines` are quads of recognised text."""
        h, w = image.shape[:2]
        k = min(1.0, 1000 / max(h, w))
        small = cv2.resize(image, (max(1, round(w * k)), max(1, round(h * k))),
                           interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
        paper = self._paper(lab)
        if paper is None:                      # A photograph or poster fills the page
            return []
        away = np.linalg.norm((lab - paper) * np.float32([1, 1.6, 1.6]), axis=2)
        noise = float(np.median(away))
        marks = (away > max(16, 4 * noise)).astype(np.uint8)
        text = np.zeros((sh, sw), np.uint8)
        for quad in lines:
            q = np.asarray(quad, float) * k
            tall = min(np.hypot(*(q[3] - q[0])), np.hypot(*(q[1] - q[0])))
            middle = q.mean(0)
            grown = middle + (q - middle) * (1 + .25 * tall / np.maximum(1, np.abs(q - middle)))
            cv2.fillPoly(text, [np.round(grown).astype(np.int32)], 1)
        clear = marks & (1 - text)
        reach = max(3, round(max(sh, sw) * .011)) | 1
        joined = cv2.morphologyEx(clear, cv2.MORPH_CLOSE, np.ones((reach, reach), np.uint8))
        # Rules and table lines are thin; opening removes them without eating into pictures.
        thin = max(3, round(max(sh, sw) * .008)) | 1
        body = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((thin, thin), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(body, connectivity=8)
        found = []
        for i in range(1, count):
            x, y, bw, bh, area = stats[i]
            if min(bw, bh) < .03 * max(sh, sw) or bw * bh < .003 * sh * sw:
                continue
            if bw * bh > .92 * sh * sw:
                continue
            within = (slice(y, y + bh), slice(x, x + bw))
            if text[within].mean() > .5:
                continue
            quad, fill = self._outline(labels[within] == i, x, y)
            ink = marks[within][labels[within] == i]
            pixels = small[within][labels[within] == i]
            tones = cv2.cvtColor(pixels[None], cv2.COLOR_RGB2GRAY)[0]
            counts = np.bincount(tones >> 3, minlength=32) / max(1, len(tones))
            spread = float(-(counts[counts > 0] * np.log2(counts[counts > 0])).sum()) / 5
            photo = spread > .55 and fill > .7
            sure = float(np.clip(.35 + .3 * fill + .25 * spread + .1 * ink.mean(), 0, .98))
            found.append((self._reach_out(lab, quad, paper) / k, sure, "photo" if photo else "graphic"))
        return self._merge(self._dotted(image, found))

    def _dotted(self, image, found):
        """A newspaper picture is as large as its dots: a pale sky and a dark sea below are one."""
        from .blend import envelope
        from .place import outline
        out, seen = [], []
        for quad, sure, kind in sorted(found, key=lambda f: -cv2.contourArea(np.float32(f[0]))):
            if any(overlap(quad, whole) > .6 for whole in seen):
                continue
            middle, size = quad.mean(0), np.maximum(np.ptp(quad, 0), 160) / 2
            screen = envelope(image, middle + size * [[-1, -1], [1, -1], [1, 1], [-1, 1]], True)
            if screen:
                dots, pitch, _ = screen
                inside = np.zeros(dots.shape, np.uint8)
                cv2.fillPoly(inside, [np.round(quad).astype(np.int32)], 1)
                level = np.median(dots[inside > 0])
                near = (dots > max(.2 * level, 4 * np.percentile(dots, 20))).astype(np.uint8)
                r = int(4 * pitch) | 1
                near = cv2.morphologyEx(near, cv2.MORPH_OPEN, np.ones((r, r), np.uint8))
                near = cv2.morphologyEx(near, cv2.MORPH_CLOSE, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
                _, labels, stats, _ = cv2.connectedComponentsWithStats(near, connectivity=8)
                own = np.bincount(labels[(inside > 0) & (labels > 0)], minlength=1)
                x, y, w, h, area = stats[own.argmax()]
                if own.any() and area > 1.1 * inside.sum() and w * h < .92 * dots.size:
                    whole, fill = self._outline(labels[y:y+h, x:x+w] == own.argmax(), x, y)
                    if fill > .85:
                        exact = outline(image, whole)
                        quad = np.array(exact["quad"]) if exact else whole
                        sure, kind = max(sure, .9), "photo"
                        seen.append(quad)
            out.append((quad, sure, kind))
        return [f for f in out if not any(f[0] is not whole and overlap(f[0], whole) > .6 for whole in seen)]

    @staticmethod
    def _paper(lab):
        """The page's own colour, or None when no plain colour dominates."""
        light = lab[..., 0]
        counts = np.bincount(np.round(light).astype(int).ravel(), minlength=256).astype(float)
        counts = np.convolve(counts, np.ones(9), "same")
        level = int(counts.argmax())
        near = np.abs(light - level) < 14
        if near.mean() < .3:
            return None
        return np.median(lab[near], 0)

    @staticmethod
    def _outline(mask, x, y):
        """An upright box, or a turned one when it fits clearly better."""
        ys, xs = np.nonzero(mask)
        h, w = mask.shape
        flat = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)
        fill = len(xs) / (w * h)
        hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
        (cx, cy), (rw, rh), turn = cv2.minAreaRect(hull)
        if turn > 45:
            rw, rh, turn = rh, rw, turn - 90
        turned = min(1., len(xs) / max(1., (rw + 1) * (rh + 1)))
        # Long pictures on a slightly crooked page gain little, but every bit of it is real.
        if turned > .85 and (turned > fill + .06 or abs(turn) > .4 and turned > .94 and
                             turned > fill + .3 * abs(np.sin(np.radians(turn)))):
            c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
            u, v = np.array([c, s]) * (rw + 1) / 2, np.array([-s, c]) * (rh + 1) / 2
            middle = np.array([cx + x + .5, cy + y + .5])
            return np.array([middle - u - v, middle + u - v, middle + u + v, middle - u + v]), \
                turned
        return flat, fill

    @staticmethod
    def _reach_out(lab, quad, paper):
        """Move sides outwards to a faint edge, such as a pale sea at the foot of a drawing."""
        quad = quad.copy()
        for side in range(4):
            a, b = quad[side], quad[(side + 1) % 4]
            along = b - a
            length = np.hypot(*along)
            inside = quad.mean(0) - (a + b) / 2
            deep = np.hypot(*inside) * 2
            out = -inside / max(1e-6, np.hypot(*inside))
            far = int(min(.35 * deep, 90)) + 12
            t = np.arange(far, dtype=np.float32)
            u = np.linspace(.12, .88, max(8, int(length * .5)), dtype=np.float32)
            points = a + u[:, None, None] * along + t[None, :, None] * out
            strip = cv2.remap(lab, np.float32(points[..., 0]), np.float32(points[..., 1]),
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            line = np.median(strip, 0)
            for end in range(far - 9, 3, -1):
                after = line[end + 2:end + 9]
                level = after.mean(0)
                if np.abs(after - level).max() > 3 or np.linalg.norm(level - paper) > 16:
                    continue
                gap = np.linalg.norm(line[1:end - 1] - level, axis=1)
                if len(gap) and gap.min() > 9 and np.linalg.norm(line[end - 2] - line[end + 2]) > 8:
                    quad[side] += out * (end + .5)
                    quad[(side + 1) % 4] += out * (end + .5)
                    break
        return quad

    @staticmethod
    def _merge(found):
        """Join boxes that mostly overlap."""
        found.sort(key=lambda f: -np.ptp(f[0][:, 0]) * np.ptp(f[0][:, 1]))
        kept = []
        for quad, sure, kind in found:
            if all(overlap(quad, other) < .6 for other, *_ in kept):
                kept.append((quad, sure, kind))
        return sorted(kept, key=lambda f: (f[0][:, 1].min(), f[0][:, 0].min()))


def overlap(a, b):
    """Shared area as a part of the smaller shape."""
    a, b = np.float32(a), np.float32(b)
    area, _ = cv2.intersectConvexConvex(a, b)
    smaller = min(cv2.contourArea(a), cv2.contourArea(b))
    return area / smaller if smaller else 0.0


def cover(image, quad):
    """Paper to hide a removed picture: RGBA pixels and their page box.

    The surroundings are continued smoothly inwards and given the paper's own grain.
    """
    h, w = image.shape[:2]
    q = np.asarray(quad, float)
    margin = max(3, round(.012 * max(np.ptp(q[:, 0]), np.ptp(q[:, 1]))))
    hole = np.zeros((h, w), np.uint8)
    cv2.fillPoly(hole, [np.round(q).astype(np.int32)], 1)
    hole = cv2.dilate(hole, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
    ys, xs = np.nonzero(hole)
    if not len(ys):
        raise ValueError("This picture is off the page.")
    ring = margin * 4 + 8
    x0, y0 = max(0, xs.min() - ring), max(0, ys.min() - ring)
    x1, y1 = min(w, xs.max() + 1 + ring), min(h, ys.max() + 1 + ring)
    crop, mask = image[y0:y1, x0:x1], hole[y0:y1, x0:x1]
    k = min(1.0, 160 / max(mask.shape))
    size = (max(4, round(mask.shape[1] * k)), max(4, round(mask.shape[0] * k)))
    known = (mask == 0).astype(np.float32)
    if known.sum() < 20:
        base = np.full(crop.shape, 255, np.float32)
        noise = 0.
    else:
        # Take the paper's level around the hole, not text or rules that happen to be near.
        near = crop[mask == 0].astype(np.float32)
        typical = np.median(near, 0)
        plain = known * (np.abs(crop - typical).max(2) < 40)
        weight = cv2.resize(plain, size, interpolation=cv2.INTER_AREA)
        level = cv2.resize(crop * plain[..., None], size, interpolation=cv2.INTER_AREA)
        sums, total = level.astype(np.float32), weight.astype(np.float32)
        reach = 1.5
        base_small = np.zeros_like(sums)
        filled = np.zeros_like(total)
        while (filled < 1).any() and reach < 400:
            blurred = cv2.GaussianBlur(total, (0, 0), reach)
            colour = cv2.GaussianBlur(sums, (0, 0), reach) / np.maximum(blurred, 1e-6)[..., None]
            fresh = (filled < 1) & (blurred > .02)
            base_small[fresh] = colour[fresh]
            filled[fresh] = 1
            reach *= 1.7
        base_small[filled < 1] = typical
        base_small = cv2.GaussianBlur(base_small, (0, 0), 2)
        base = cv2.resize(base_small, mask.shape[::-1], interpolation=cv2.INTER_CUBIC)
        soft = cv2.GaussianBlur(crop, (0, 0), 1.5).astype(np.float32)
        noise = min(12., 1.4826 * float(np.median(np.abs(crop - soft)[plain > 0]))) \
            if (plain > 0).any() else 0.
    grain = cv2.GaussianBlur(np.random.default_rng(7).normal(size=mask.shape).astype(np.float32),
                             (0, 0), .6)
    base += (grain / max(1e-6, grain.std()) * noise)[..., None]
    edge = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(.8, margin / 3))
    alpha = np.where(cv2.erode(mask, np.ones((margin, margin), np.uint8)) > 0, 1, edge)
    out = np.dstack([np.clip(base, 0, 255), np.clip(alpha, 0, 1) * 255]).round().astype(np.uint8)
    return out, (int(x0), int(y0), int(x1), int(y1))
