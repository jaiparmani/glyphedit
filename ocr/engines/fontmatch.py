"""Rank fonts by drawing the known text in each and comparing it with the scan."""
import cv2
import numpy as np

from ..catalog import CHAR_INDEX, catalog, load
from ..interfaces import Match

DETAIL = 80                                    # Fonts drawn after the metric comparison


def normal(text):
    """Letters as they are drawn: OCR reports plain quotes for curly ones."""
    return text


class SynthesisMatcher:
    name = "synthesis"

    def rank(self, samples, fonts, top=5):
        words = [(i, w, line.scale) for i, line in enumerate(samples) for w in line.words
                 if len(w.text) > 0 and all(c in CHAR_INDEX for c in w.text)
                 and w.x1 - w.x0 > 1 and w.bottom - w.top > 1]
        if not words:
            return []
        words.sort(key=lambda w: (w[0] > 0, -len(w[1].text)))
        words = words[:14]
        rows = [catalog.row[f.id] for f in fonts]
        fit = self._fit(words, catalog.metrics[rows])
        order = np.argsort(fit["cost"])
        order = order[np.isfinite(fit["cost"][order])][:DETAIL]
        scored = []
        for k in order:
            likeness = self._compare(words, fonts[k], fit["size"][k], fit["spacing"][k])
            if likeness is None:
                continue
            # The drawing decides; metrics separate near-identical drawings.
            score = likeness * np.exp(-.9 * fit["cost"][k])
            scored.append((float(score), k))
        scored.sort(reverse=True)
        matches, seen = [], set()
        for score, k in scored:
            font = fonts[k]
            if font.family in seen:
                continue
            seen.add(font.family)
            size, spacing, stretch = float(fit["size"][k]), float(fit["spacing"][k]), 1.0
            if abs(spacing) > .012 * size:
                # Letters can be set closer, or be narrower themselves. Draw both and compare.
                other = self._compare(words, font, size, 0.0, float(fit["squeeze"][k]))
                plain = self._compare(words, font, size, spacing)
                if other is not None and other > plain + .01:
                    score *= other / max(plain, 1e-6)
                    spacing, stretch = 0.0, float(fit["squeeze"][k])
            matches.append(Match(font, min(score, 1.0), size, spacing, stretch,
                                 float(fit["base"][k])))
            if len(matches) == top:
                break
        return sorted(matches, key=lambda m: -m.score)

    def _fit(self, words, metrics):
        """Solve size, baseline and letter spacing for all fonts at once, by least squares."""
        fonts = len(metrics)
        lines = sorted({w[0] for w in words})
        extents, tops, bottoms, areas, counts = [], [], [], [], []
        for _, word, _ in words:
            glyphs = metrics[:, [CHAR_INDEX[c] for c in word.text]]
            pen = np.concatenate([np.zeros((fonts, 1)), np.cumsum(glyphs[:, :, 0], 1)[:, :-1]], 1)
            extents.append((pen + glyphs[:, :, 2]).max(1) - (pen + glyphs[:, :, 1]).min(1))
            tops.append(glyphs[:, :, 3].max(1))
            bottoms.append(glyphs[:, :, 4].min(1))
            areas.append(glyphs[:, :, 5].sum(1))
            counts.append(len(word.text) - 1)
        extents, tops, bottoms, areas = (np.stack(a, 1) for a in (extents, tops, bottoms, areas))
        width = np.array([w.x1 - w.x0 for _, w, _ in words])
        top = np.array([w.top for _, w, _ in words])
        bottom = np.array([w.bottom for _, w, _ in words])
        ink = np.array([w.alpha.sum() / s ** 2 for _, w, s in words])
        which = np.array([w[0] for w in words])
        # Vertical: y = base(line) - size * metric
        num = den = 0
        for i in lines:
            here = which == i
            y = np.concatenate([top[here], bottom[here]])
            m = np.concatenate([tops[:, here], bottoms[:, here]], 1)
            dm, dy = m - m.mean(1, keepdims=True), y - y.mean()
            num, den = num - (dm * dy).sum(1), den + (dm ** 2).sum(1)
        size = num / np.maximum(den, 1e-9)
        size = np.where(size > 0, size, np.nan)
        first = which == lines[0]
        base = (np.concatenate([top[first], bottom[first]])[None] + size[:, None] *
                np.concatenate([tops[:, first], bottoms[:, first]], 1)).mean(1)
        vertical = 0
        for i in lines:
            here = which == i
            y = np.concatenate([top[here], bottom[here]])[None] + size[:, None] * \
                np.concatenate([tops[:, here], bottoms[:, here]], 1)
            vertical = vertical + ((y - y.mean(1, keepdims=True)) ** 2).sum(1)
        vertical = np.sqrt(vertical / (2 * len(words))) / size
        # Horizontal: width = size * natural + spacing * gaps
        gaps = np.array(counts, float)
        rest = width[None] - size[:, None] * extents
        spacing = (rest * gaps).sum(1) / max(1, (gaps ** 2).sum())
        error = np.sqrt(((rest - spacing[:, None] * gaps) ** 2).mean(1)) / size
        weight = np.abs(np.log(np.maximum(ink.sum(), 1e-6) /
                               np.maximum((areas * size[:, None] ** 2).sum(1), 1e-6)))
        cost = 4 * vertical + 2.5 * error + 3.0 * np.abs(spacing) / size + .5 * weight
        natural = size[:, None] * extents
        squeeze = np.clip((natural * width).sum(1) / (natural ** 2).sum(1), .5, 1.6)
        return dict(size=size, base=base, spacing=spacing, squeeze=squeeze,
                    cost=np.where(np.isfinite(cost), cost, np.inf))

    def _compare(self, words, font, size, spacing, stretch=1.0):
        """Overlap of drawn and scanned ink, 0..1, averaged over the words."""
        total = weight = 0
        for _, word, scale in words[:8]:
            seen = word.alpha
            zoom = min(1.0, 40 / max(1, seen.shape[0]))
            if zoom < 1:
                seen = cv2.resize(seen, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
            h, w = seen.shape
            if h < 4 or w < 3:
                continue
            k = scale * zoom
            try:
                drawn = draw_tight(word.text, font, size * k * 2, spacing * k * 2, stretch)
            except OSError:
                return None
            if drawn is None:
                return None
            pad = 3
            # Keep the drawn size: a wrong height or width should cost likeness.
            dh, dw = max(1, round(drawn.shape[0] / 2)), max(1, round(drawn.shape[1] / 2))
            drawn = cv2.resize(drawn, (dw, dh), interpolation=cv2.INTER_AREA)
            H, W = max(h, dh) + 2 * pad, max(w, dw) + 2 * pad
            a, b = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
            a[pad:pad+h, pad:pad+w] = seen
            b[pad:pad+dh, pad:pad+dw] = drawn
            a, b = cv2.GaussianBlur(a, (0, 0), .9), cv2.GaussianBlur(b, (0, 0), .9)
            best = 0
            norm = np.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-6
            shift = cv2.matchTemplate(cv2.copyMakeBorder(a, 3, 3, 3, 3, cv2.BORDER_CONSTANT), b,
                                      cv2.TM_CCORR)
            best = float(shift.max() / norm)
            total += best * w
            weight += w
        # Correlation of unrelated words is already about 0.6; spread the useful range.
        return max(0.0, (total / weight - .5) / .5) if weight else None


def draw_tight(text, font, size, spacing=0.0, stretch=1.0):
    """Ink coverage of a word cropped to its ink."""
    from .render import coverage
    alpha, _ = coverage([(text, 0.0)], font, size, spacing, stretch)
    rows, cols = np.flatnonzero(alpha.max(1) > .4), np.flatnonzero(alpha.max(0) > .4)
    if not len(rows):
        return None
    return alpha[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
