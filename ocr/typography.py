"""Measure how printed text looks: ink, colour, baseline, spacing, blur and grain."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import geometry as geo
from .shaping import clusters, shaped


@dataclass
class Word:
    text: str
    x0: float                       # Ink bounds in the line's rectified pixels
    x1: float
    top: float
    bottom: float
    alpha: np.ndarray = None        # Ink coverage of the tight box, at Line.scale


@dataclass
class Line:
    text: str
    quad: np.ndarray
    width: float
    height: float
    sag: float                      # Curvature of the baseline, rectified pixels
    scale: float                    # Measurement pixels per rectified pixel
    pad: float                      # Rectified pixels around the quad in `alpha`
    alpha: np.ndarray
    ink: np.ndarray                 # RGB
    paper: np.ndarray               # RGB
    words: list = field(default_factory=list)
    other: np.ndarray = None        # Way from paper to another ink that crosses the text, as a stamp


def separate(crop, known_ink=None, other=None):
    """Split a crop into ink coverage (0..1), ink colour and paper colour.

    Tight crops of heavy type can hold more ink than paper; `known_ink` settles which is which.
    `other` is the way from paper to a second ink, which is left out.
    """
    if other is not None:
        return _apart(crop, known_ink, other)
    if known_ink is None and min(crop.shape[:2]) >= 12:
        level = _even_light(crop)
        if level is not None:
            alpha, ink, paper = _separate(level[0], None)
            # Report colours as they appear on the page.
            solid = alpha > .85
            if solid.sum() > 20:
                ink = np.median(crop[solid], 0).astype(np.float32)
                paper = np.median(crop[alpha < .1], 0).astype(np.float32)
            return alpha, ink, paper
    return _separate(crop, known_ink)


def _clarity(values):
    """How well two groups explain the values (Otsu's criterion), 0..1."""
    values = np.clip(values, *np.percentile(values, (.5, 99.5)))
    spread = np.ptp(values)
    if spread < 1:
        return 0.0
    counts, edges = np.histogram(values, 64)
    share, mids = counts / counts.sum(), (edges[1:] + edges[:-1]) / 2
    low = np.cumsum(share)
    mean = np.cumsum(share * mids)
    between = (mean[-1] * low - mean) ** 2 / np.maximum(low * (1 - low), 1e-9)
    return float(between.max() / values.var())


def _even_light(crop):
    """Remove shadows and glare when that makes ink and paper easier to tell apart.

    Paper is whatever dominates a neighbourhood larger than the letters.
    """
    h, w = crop.shape[:2]
    k = max(1, h // 48)
    small = cv2.resize(crop, (max(8, w // k), max(8, h // k)), interpolation=cv2.INTER_AREA)
    size = min(255, int(small.shape[0] * .8) | 1)
    edge = size // 2
    wide = cv2.copyMakeBorder(small, edge, edge, edge, edge, cv2.BORDER_REPLICATE)
    paper = cv2.medianBlur(wide, size)[edge:-edge or None, edge:-edge or None]
    paper = cv2.GaussianBlur(paper.astype(np.float32), (0, 0), max(1, size / 12))
    luma = np.float32([.3, .59, .11])
    if np.ptp(np.percentile(paper @ luma, (3, 97))) < 25:
        return None                            # The light is already even
    before = _clarity((small @ luma).ravel())

    def level(image, paper):
        typical = np.median(paper.reshape(-1, 3), 0)
        return np.clip(image * (typical + 8) / (paper + 8), 0, 255)
    best = (_clarity((level(small, paper) @ luma).ravel()), paper)
    # A hard shadow edge is sharper than any local average. Painting over the strokes keeps it.
    n = int(small.shape[0] * .35) | 1
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    for shape in (cv2.MORPH_CLOSE, cv2.MORPH_OPEN):     # Dark type, then light type
        paper = cv2.morphologyEx(wide, shape, disc)[edge:-edge or None, edge:-edge or None]
        paper = cv2.GaussianBlur(paper.astype(np.float32), (0, 0), max(1, n / 6))
        clear = _clarity((level(small, paper) @ luma).ravel())
        if clear > max(best[0], before) + .03:
            best = (clear, paper)
    if best[0] < before - .02:                 # Heavy type can outweigh its own paper
        return None
    paper = cv2.resize(best[1], (w, h), interpolation=cv2.INTER_LINEAR)
    return level(crop, paper).astype(np.uint8), paper


def unmix(delta, text, other):
    """Amounts of two inks, 0 to 1, in the difference from paper. Each ink is its own difference."""
    aa, bb, ab = text @ text, other @ other, text @ other
    p, q = delta @ text, delta @ other
    det = max(aa * bb - ab * ab, 1e-6)
    a, b = (p * bb - q * ab) / det, (q * aa - p * ab) / det
    a, b = np.where(b < 0, p / aa, a), np.where(a < 0, q / bb, b)
    return np.clip(a, 0, 1).astype(np.float32), np.clip(b, 0, 1).astype(np.float32)


def _apart(crop, ink, other):
    paper = np.median(crop[_plain(crop, ink)], 0).astype(np.float32)
    return unmix(crop.astype(np.float32) - paper, ink - paper, other)[0], ink, paper


def _plain(crop, ink):
    """The pixels that differ most from an ink: paper."""
    far = np.abs(crop.astype(np.float32) - ink).sum(2)
    return far >= np.percentile(far, 60)


def second_ink(crop):
    """Find print in another colour that runs across a line, such as a stamp over an amount.

    Returns (ink of the text, way from paper to the other ink) or None. Coloured words beside
    black ones are part of the text and do not count.
    """
    h, w = crop.shape[:2]
    if h < 16 or w < 16:
        return None
    soft = cv2.GaussianBlur(crop, (0, 0), .8).astype(np.float32)
    paper = np.median(soft.reshape(-1, 3)[::3], 0)
    delta = soft - paper
    size = np.linalg.norm(delta, axis=2)
    strong = size > max(40, .5 * np.percentile(size, 97))
    if not 60 < strong.sum() < .6 * h * w:
        return None
    way = delta[strong] / size[strong][:, None]
    middle = way.mean(0)
    _, axes = np.linalg.eigh(np.cov((way - middle).T))
    along = (way - middle) @ axes[:, 2]
    ends = np.stack([way[along <= np.percentile(along, 10)].mean(0), way[along >= np.percentile(along, 90)].mean(0)])
    for _ in range(6):
        near = ((way[:, None] - ends) ** 2).sum(2).argmin(1)
        if min((near == 0).sum(), (near == 1).sum()) < .06 * len(way):
            return None
        ends = np.stack([np.median(way[near == k], 0) for k in (0, 1)])
    apart = np.linalg.norm(ends[0] - ends[1])
    place = (way - ends[0]) @ (ends[1] - ends[0]) / max(apart ** 2, 1e-9)
    if apart < .16 or ((place > .4) & (place < .6)).mean() > .1:
        return None                            # One ink, with the colour noise of a photo
    kinds = np.zeros((2, h, w), np.uint8)
    for k in (0, 1):
        kinds[k][strong] = near == k
    # Fringes of compressed colour are thin. Print in another colour has a body of its own.
    kinds = [cv2.morphologyEx(k, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) for k in kinds]
    found = []
    for k, other in ((0, 1), (1, 0)):
        text, over = kinds[k], kinds[other]
        rows, rows2 = np.flatnonzero(text.sum(1) > 1), np.flatnonzero(over.any(1))
        if len(rows) < 6 or len(rows2) < 6:
            continue
        spread = text.any(0).mean()
        shared = cv2.dilate(text, np.ones((1, h | 1), np.uint8)).any(0)[over.any(0)].mean()
        runs_out = over[:2].any() or over[-2:].any()
        found.append((spread - .8 * bool(text[:2].any() or text[-2:].any()), shared, runs_out, k))
    if not found:
        return None
    _, shared, runs_out, k = max(found)
    if shared < .4 or not runs_out:
        return None
    strength = [np.median(size[strong][near == j]) for j in (k, 1 - k)]
    core = crop[strong][near == k]
    ink = np.median(core[size[strong][near == k] >= strength[0]], 0).astype(np.float32)
    top = np.percentile(size[strong][near == 1 - k], 70)
    return ink, (ends[1 - k] * top).astype(np.float32)


def _separate(crop, known_ink):
    pixels = crop.reshape(-1, 3).astype(np.float32)
    step = max(1, len(pixels) // 20000)
    sample = pixels[::step]
    spread = np.percentile(sample, 98, 0) - np.percentile(sample, 2, 0)
    if spread.max() < 12:
        return np.zeros(crop.shape[:2], np.float32), sample.mean(0), sample.mean(0)
    axis_low, axis_high = np.percentile(sample.sum(1), (5, 95))
    seeds = np.stack([sample[sample.sum(1) <= axis_low].mean(0),
                      sample[sample.sum(1) >= axis_high].mean(0)])
    labels = np.argmin(((sample[:, None] - seeds) ** 2).sum(2), 1).astype(np.int32)[:, None]
    _, labels, centres = cv2.kmeans(sample, 2, labels, (3, 20, .5), 1, cv2.KMEANS_USE_INITIAL_LABELS)
    near = lambda p: np.argmin(((p.reshape(-1, 1, 3) - centres) ** 2).sum(2), 1)
    h, w = crop.shape[:2]
    # Paper touches the frame of the crop more than ink does.
    edge = max(1, h // 12)
    frame = np.concatenate([crop[:edge].reshape(-1, 3), crop[-edge:].reshape(-1, 3),
                            crop[:, :edge].reshape(-1, 3), crop[:, -edge:].reshape(-1, 3)])
    paper_id = int(near(frame.astype(np.float32)).mean() > .5)
    if known_ink is not None:
        paper_id = int(np.argmax(((centres - known_ink) ** 2).sum(1)))
    ink = near(pixels).reshape(h, w) != paper_id
    # Let the paper colour vary slowly, for shading and gradients.
    keep = (~cv2.dilate(ink.astype(np.uint8), np.ones((3, 3))).astype(bool)).astype(np.float32)
    if keep.mean() < .05:
        keep = (~ink).astype(np.float32)
    sigma = max(4, h * .8)
    # Paper shading is smooth, so estimate it on a small copy.
    k = max(1, int(sigma / 5))
    small = (max(1, w // k), max(1, h // k))

    def blur(a):
        a = cv2.resize(a, small, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(a, (0, 0), sigma / k, borderType=cv2.BORDER_REPLICATE)
    weight = blur(keep) + 1e-4
    flat = centres[paper_id]
    paper = (blur(crop * keep[..., None]).reshape(*weight.shape, 3) + 1e-4 * flat) / weight[..., None]
    paper = cv2.resize(paper.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    delta = crop.astype(np.float32) - paper
    distance = np.linalg.norm(delta, axis=2)
    if not ink.any():
        return np.zeros((h, w), np.float32), flat, flat
    # Stroke centres show the true ink colour; edges are mixed with paper.
    limit = np.percentile(distance[ink], 70)
    colour = np.median(crop[ink & (distance >= limit)], 0).astype(np.float32)
    axis = colour - paper
    alpha = (delta * axis).sum(2) / np.maximum((axis ** 2).sum(2), 25)
    # Uneven light makes the same ink lighter in places. Level it along the line.
    core = ((alpha > .5) & ink).astype(np.float32)
    if core.sum() > 50 and w > 2 * h:
        reach = max(3, h * .7)
        columns = lambda m: cv2.GaussianBlur(m.sum(0)[None].astype(np.float32), (0, 0), reach)[0]
        solid = (columns(np.where(core > 0, alpha, 0)) + .5) / (columns(core) + .5)
        usual = np.median(solid[core.any(0)])
        if np.ptp(np.percentile(solid[core.any(0)], (5, 95))) > .12:
            alpha = alpha * np.clip(usual / solid, .6, 1.7)
    local = paper[ink].mean(0)
    return np.clip(alpha, 0, 1).astype(np.float32), colour, local


def clean(alpha, pad, height):
    """Remove rules, specks and parts of neighbouring lines. Sizes are in alpha pixels."""
    solid = (alpha > .4).astype(np.uint8)
    faint = alpha[(alpha > 0) & (alpha < .4)]
    if len(faint) > .3 * alpha.size and faint.mean() > .06:
        # Rough surfaces (wood, brick, fabric) add thin streaks: keep only stroke-like shapes.
        distance = cv2.distanceTransform(solid, cv2.DIST_L2, 3)
        stroke = 2 * float(np.percentile(distance[solid > 0], 85)) if solid.any() else 0
        size = int(stroke * .4) | 1
        if size >= 3:
            shape = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
            body = cv2.morphologyEx(solid, cv2.MORPH_OPEN, shape(size))
            solid = solid & cv2.dilate(body, shape(2 * size + 1))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    keep = np.zeros(count, bool)
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        mid = y + h / 2 - pad
        if not 0 <= mid <= height:
            continue
        if area < max(2, (height * .03) ** 2):
            continue
        # Type sits inside the padding. What runs off the crop is a page edge or the next line.
        if pad >= 2 and (y == 0 or y + h == alpha.shape[0]):
            continue
        if (w > 3 * height and h < .15 * height) or h > 1.7 * height:
            continue
        # Pieces that only touch the edge of the crop belong to another line.
        outside = max(0, min(h, pad - y)) + max(0, y + h - pad - height)
        if outside > .6 * h:
            continue
        keep[i] = True
    mask = keep[labels]
    near = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    other = (solid > 0) & ~mask
    return np.where(near & ~other, alpha, 0).astype(np.float32), mask, stats[keep] if count else []


def scan_line(image, quad, sag=0.0, pad_share=.25, target=44, most=3.0):
    height = geo.size(quad)[1]
    scale = float(np.clip(target / height, .25, most))
    pad = height * pad_share
    crop = geo.rectify(image, quad, pad, scale, sag)
    second = second_ink(crop)
    alpha, ink, paper = separate(crop, *second) if second else separate(crop)
    return crop, alpha, ink, paper, scale, pad, second and second[1]


def refine(image, quad, hindi=False):
    """Find the true baseline direction and ink outline of a detected line."""
    found, close = _outline(image, quad, .25, hindi), _outline(image, quad, .1, hindi)
    if found is None or close is None:
        return found or close
    # The wider margin can take in the table behind a photographed page and mistake it for paper.
    # The two outlines then disagree, and the closer look is right.
    corners = lambda page: np.concatenate([page.min(0), page.max(0)])
    apart = np.abs(corners(found[0]) - corners(close[0])).max()
    return close if apart > .15 * geo.size(quad)[1] else found


def _headline(mask, height):
    """Points (x, y) along the bar that Hindi letters hang from, where there is one."""
    found, step = [], max(4, int(height * .5))
    for a in range(0, mask.shape[1] - step, step):
        rows = mask[:mask.shape[0] * 3 // 5, a:a + 2 * step].mean(1)    # Never below the middle
        top = int(np.argmax(rows))
        if rows[top] > .85:
            near = slice(max(0, top - 3), top + 4)
            bar = np.where(rows[near] > .5 * rows[top], rows[near], 0)
            found.append((a + step, float((np.arange(near.start, near.start + len(bar)) * bar).sum() / bar.sum())))
    return np.array(found, float).reshape(-1, 2)


def _outline(image, quad, margin, hindi=False):
    _, alpha, _, _, scale, pad, _ = scan_line(image, quad, pad_share=margin)
    height = geo.size(quad)[1] * scale
    _, mask, stats = clean(alpha, pad * scale, height)
    if not len(stats):
        return None
    big = stats[stats[:, 3] > .3 * height]
    slope = sag = 0.0
    width = geo.size(quad)[0] * scale
    # Signs below Hindi letters make their lower ends uneven, so its headline shows the direction.
    points = _headline(mask, height) if hindi else \
        np.stack([big[:, 0] + big[:, 2] / 2, big[:, 1] + big[:, 3]], 1).astype(float)
    reliable = width > 4 * height and len(points) >= 5
    if reliable:
        x, y = points.T
        i, j = np.triu_indices(len(x), 1)
        far = np.abs(x[i] - x[j]) > width * .2
        if far.any():
            slope = float(np.median((y[i] - y[j])[far] / (x[i] - x[j])[far]))
            base = np.median(y - slope * x)
            for _ in range(5):
                error = y - slope * x - base
                near = np.abs(error) < .08 * height
                if near.sum() < 4:
                    break
                slope, base = np.polyfit(x[near], y[near], 1)
            slope, sag = _bend(x, y, slope, base, height)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = np.concatenate(contours)[:, 0].astype(np.float64)
    if np.ptp(points[:, 1]) > 1.4 * height:    # This is not a line of text
        return None
    hull = cv2.convexHull(points.astype(np.float32))[:, 0].astype(np.float64)
    # Contours run through pixel centres; grow them to pixel edges.
    corners = np.concatenate([hull + d for d in ([0, 0], [1, 0], [0, 1], [1, 1])])
    matrix = geo.homography(quad)
    page = geo.project(matrix, corners / scale - pad)
    ends = geo.project(matrix, [[0, 0], [100, 100 * slope]])
    direction = (ends[1] - ends[0]) / np.hypot(*(ends[1] - ends[0]))
    return page, direction, reliable, sag / scale


def _bend(x, y, slope, base, height):
    """Fit a gentle curve to letter bottoms, as on a jar or a rolled page."""
    left, right = x.min(), x.max()
    if len(x) < 6:
        return slope, 0.0
    near = np.abs(y - slope * x - base) < .22 * height
    if near.sum() < 6:
        return slope, 0.0
    flat = np.median(np.abs(y[near] - slope * x[near] - base))
    a, b, c = np.polyfit(x[near], y[near], 2)
    for _ in range(4):
        error = np.abs(y - np.polyval([a, b, c], x))
        good = error < .07 * height
        if good.sum() < max(6, .5 * len(x)):
            return slope, 0.0
        a, b, c = np.polyfit(x[good], y[good], 2)
    sag = -a * (right - left) ** 2 / 4
    bent = np.median(np.abs(y[good] - np.polyval([a, b, c], x[good])))
    if abs(sag) < .04 * height or abs(sag) > .6 * height or bent > .6 * flat:
        return slope, 0.0
    return float(b + a * (left + right)), float(sag)


def letters_of(token):
    """The letters of a word as they take up room: signs of Hindi belong to their letter."""
    return clusters(token) if shaped(token) else list(token)


def split_words(mask, tokens):
    """Column ranges of each token, found from the widest gaps in the ink."""
    columns = np.flatnonzero(mask.any(0))
    if not len(columns):
        return []
    left, right = int(columns[0]), int(columns[-1]) + 1
    if len(tokens) == 1:
        return [(left, right)]
    tokens = [letters_of(t) for t in tokens]
    jumps = np.flatnonzero(np.diff(columns) > 1)
    gaps = [(columns[k] + 1, columns[k + 1]) for k in jumps]
    if len(gaps) >= len(tokens) - 1:
        # Prefer wide gaps that sit where the text says a space should be.
        total = sum(len(t) for t in tokens) + len(tokens) - 1
        expected = np.cumsum([len(t) + 1 for t in tokens])[:-1] - .5
        width = np.array([b - a for a, b in gaps], float)
        centre = np.array([(a + b) / 2 for a, b in gaps])
        place = (centre - left) / (right - left)
        cost = np.array([[-w / width.max() + 2.5 * abs(p - e / total)
                          for w, p in zip(width, place)] for e in expected])
        # Ordered assignment by dynamic programming.
        n, m = cost.shape
        best = np.full((n + 1, m + 1), np.inf)
        best[0] = 0
        for i in range(1, n + 1):
            for j in range(i, m + 1):
                best[i, j] = min(best[i, j-1], best[i-1, j-1] + cost[i-1, j-1])
        picked, i, j = [], n, m
        while i:
            if j > i and best[i, j] == best[i, j-1]:
                j -= 1
            else:
                picked.append(gaps[j-1])
                i, j = i - 1, j - 1
        picked.reverse()
        return list(zip([left] + [b for _, b in picked], [a for a, _ in picked] + [right]))
    # Touching words: fall back to proportional positions.
    total = sum(len(t) for t in tokens) + len(tokens) - 1
    out, at = [], 0
    for t in tokens:
        a, b = at / total, (at + len(t)) / total
        out.append((left + a * (right - left), left + b * (right - left)))
        at += len(t) + 1
    return out


def ink_box(alpha, a, b, top, bottom):
    """Edges (x0, x1, y0, y1) of the ink in a pixel box, to a fraction of a pixel.

    A blurred outline crosses half coverage where the sharp one was, so the edge is
    interpolated there. Counting whole pixels makes small type measure up to 10% too large.
    """
    y, x = max(0, top - 2), max(0, a - 2)
    part = alpha[y:bottom + 2, x:b + 2]
    out = []
    for peaks, start in ((part.max(0), x), (part.max(1), y)):
        level = .5 * min(1.0, float(peaks.max()))
        on = np.flatnonzero(peaks > level)
        if not len(on):
            return float(a), float(b), float(top), float(bottom)
        for i, step in ((on[0], -1), (on[-1], 1)):
            j = i + step
            beyond = float(peaks[j]) if 0 <= j < len(peaks) else 0.0
            share = (float(peaks[i]) - level) / max(float(peaks[i]) - beyond, 1e-6)
            out.append(start + i + .5 + step * share)
    return tuple(float(v) for v in out)


def measure(image, quad, text, sag=0.0):
    """Full measurement of one line, in its rectified space."""
    crop, raw, ink, paper, scale, pad, other = scan_line(image, quad, sag)
    width, height = geo.size(quad)
    alpha, mask, _ = clean(raw, pad * scale, height * scale)
    line = Line(text, np.asarray(quad, float), width, height, sag, scale, pad, alpha, ink, paper,
                other=other)
    tokens = text.split()
    for token, (a, b) in zip(tokens, split_words(mask, tokens)):
        a, b = int(a), max(int(a) + 1, int(np.ceil(b)))
        rows = np.flatnonzero(mask[:, a:b].any(1))
        cols = np.flatnonzero(mask[:, a:b].any(0))
        if not len(rows):
            continue
        a, b = a + cols[0], a + cols[-1] + 1
        top, bottom = rows[0], rows[-1] + 1
        x0, x1, y0, y1 = ink_box(alpha, a, b, top, bottom)
        line.words.append(Word(token, x0 / scale - pad, x1 / scale - pad, y0 / scale - pad,
                               y1 / scale - pad, alpha[top:bottom, a:b]))
    return line


def edge_profile(alpha):
    """Mean ink coverage at each distance from the outline, -4 (paper) to 4 (ink) pixels."""
    solid = (cv2.GaussianBlur(alpha, (0, 0), .8) > .5).astype(np.uint8)
    inside = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - solid, cv2.DIST_L2, 5)
    distance = np.round(inside - outside).astype(int)
    out = np.full(9, np.nan)
    for i, d in enumerate(range(-4, 5)):
        here = distance == d
        if here.sum() > 15:
            out[i] = alpha[here].mean()
    # Compare the shape of the step, not faint texture on either side of it.
    low, high = np.nanmin(out), np.nanmax(out)
    return (out - low) / max(.2, high - low)


def grain(image, quad):
    """Brightness noise inside the ink, or of the paper when strokes are too thin."""
    crop = geo.rectify(image, quad, 2)
    alpha, _, _ = separate(crop)
    core = cv2.erode((alpha > .6).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
    luma = crop.astype(np.float32) @ np.array([.299, .587, .114], np.float32)
    rough = luma - cv2.GaussianBlur(luma, (0, 0), 1.2)
    clear = cv2.erode((alpha < .08).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
    level = lambda m: 1.85 * float(np.median(np.abs(rough[m]))) if m.sum() > 40 else None
    paper, ink = level(clear), level(core)
    if ink is None:
        return min(20.0, paper or 0.0)
    # Thin strokes have no flat core, so their edges can pass for noise.
    return min(20.0, ink, 2.5 * paper + 1 if paper is not None else 4.0)


# Characters that belong together in times, amounts, dates and codes: 10:30, 1,250.00, 24/7.
TIGHT = set("0123456789.,:;/-–'’%$€£₹()+*#=")


def restore_spaces(line, advances):
    """Put back spaces the recogniser dropped between words, using the gaps in the ink.

    `advances` maps characters to typical widths. Returns corrected text. The recogniser is
    usually right, so a space needs a gap as wide as the other word gaps on the line, and never
    goes between digits: a "1" has as much white around it as a narrow space.
    """
    tokens = line.text.split()
    ink = (line.alpha > .4).any(0)
    if not tokens or not ink.any() or len(line.words) != len(tokens):
        return line.text
    body = line.height * line.scale
    spans = [(int(round((w.x0 + line.pad) * line.scale)), int(round((w.x1 + line.pad) * line.scale)))
             for w in line.words]
    between = [b[0] - a[1] for a, b in zip(spans, spans[1:])]
    inside = []
    for a, b in spans:
        columns = a + np.flatnonzero(ink[a:b])
        jumps = np.flatnonzero(np.diff(columns) > 1)
        inside.append([(columns[j] + 1, columns[j + 1]) for j in jumps])
    letter = [b - a for gaps in inside for a, b in gaps]
    floor = max(.15 * body, 2.4 * np.median(letter) if len(letter) > 4 else 0,
                .6 * np.median(between) if between else 0)
    out = []
    for token, (start, end), gaps in zip(tokens, spans, inside):
        wide = [(a, b) for a, b in gaps if b - a > floor]
        if not wide or len(token) < 4:
            out.append(token)
            continue
        # Match the ink before each gap, without the gaps, with the letters it must hold.
        letters = letters_of(token)
        total = np.cumsum([advances.get(c, .55) for c in letters])
        solid = end - start - sum(b - a for a, b in wide)
        cuts, lost = set(), 0
        # Letters carry a little white on both sides, which each piece of ink lacks at its ends.
        white = .09
        unit = solid / max(total[-1] - white * (len(wide) + 1), .1)
        for k, (a, b) in enumerate(wide):
            place = (a - start - lost) / unit + white * (k + 1)
            lost += b - a
            j = int(np.argmin(np.abs(total[:-1] - place))) + 1
            if abs(total[j-1] - place) > .3 or letters[j-1] in TIGHT and letters[j] in TIGHT or \
                    letters[j] in "।॥":
                continue
            cuts.add(j)
        at = [0, *sorted(cuts), len(letters)]
        out.append(" ".join("".join(letters[i:j]) for i, j in zip(at, at[1:])))
    fixed = " ".join(out).split()
    if len(fixed) == len(tokens):
        return line.text
    # Every word must now be about as wide as its letters say. If not, leave the text alone.
    mask = np.zeros(line.alpha.shape, bool)
    mask[:, spans[0][0]:spans[-1][1]] = line.alpha[:, spans[0][0]:spans[-1][1]] > .4
    seen = np.array([b - a for a, b in split_words(mask, fixed)], float)
    due = np.array([sum(advances.get(c, .55) for c in letters_of(t)) for t in fixed]) - .08
    ratio = seen / due
    off = np.abs(ratio / np.median(ratio) - 1) * np.minimum(due, 2)
    return " ".join(fixed) if (off < .5).all() else line.text


def small_caps(line):
    """True when capitals after the first letter of each word are printed smaller."""
    if shaped(line.text) or not line.text.isupper() or sum(c.isalpha() for c in line.text) < 4:
        return False
    votes = []
    for word in line.words:
        if len(word.text) < 3 or not word.text.isalpha():
            continue
        solid = (word.alpha > .4).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(solid)
        parts = sorted((s for s in stats[1:] if s[3] > .4 * solid.shape[0]), key=lambda s: s[0])
        if len(parts) < 3:
            continue
        rest = np.median([p[1] for p in parts[1:]])
        votes.append((rest - parts[0][1]) / solid.shape[0] > .1)
    return len(votes) > 0 and all(votes)
