"""Where exactly a printed picture ends: its true sides, corners, rims and softness."""
from math import erf

import cv2
import numpy as np

BEYOND = 14                                    # Pixels of page seen past the search
DEEPER = 12                                    # And inside it, for a picture found with a rule
STEP = .5                                      # Sampling distance across a side, in pixels
_X = np.linspace(-4, 4, 801)
_RISE = np.array([.5 + .5 * erf(v / 2 ** .5) for v in _X])


def rise(d, soft):
    """Coverage of a blurred edge at signed distance `d`, positive inside."""
    return np.interp(d / max(soft, .2), _X, _RISE).astype(np.float32)


def lab(rgb):
    return cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def _strip(image, a, b, out, near, far, smooth):
    """Colours along lines across a side: rows run along it, columns from `near` inside to `far`."""
    length = float(np.hypot(*(b - a)))
    u = np.linspace(.03, .97, int(np.clip(length, 12, 360)), dtype=np.float32)
    t = np.arange(-near, far + STEP, STEP, dtype=np.float32)
    p = a + u[:, None, None] * (b - a) + t[None, :, None] * out
    strip = cv2.remap(image, np.float32(p[..., 0]), np.float32(p[..., 1]), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    return u * length, t, cv2.GaussianBlur(strip, (1, smooth), 0)


def _steps(strip):
    """Strength of the change across the side, per pixel of distance."""
    d = np.zeros(strip.shape[:2], np.float32)
    d[:, 1:-1] = np.linalg.norm(strip[:, 2:] - strip[:, :-2], axis=2) / (2 * STEP)
    return d


def _tops(steps, floor):
    """Local maxima above `floor`."""
    top = np.zeros(steps.shape, bool)
    top[:, 1:-1] = (steps[:, 1:-1] >= steps[:, :-2]) & (steps[:, 1:-1] > steps[:, 2:])
    return top & (steps > floor)


def _refined(steps, t, row, col):
    a, b, c = steps[row, col - 1], steps[row, col], steps[row, col + 1]
    return t[col] + STEP * .5 * (a - c) / np.where(np.abs(a - 2 * b + c) < 1e-6, 1, a - 2 * b + c)


def _lines(u, v, rows, length, most=5):
    """Straight lines v = k * u + m that many rows agree on: [(k, m, members)]."""
    found, left = [], np.ones(len(u), bool)
    slopes = np.linspace(-.06, .06, 2 * int(np.clip(length * .05, 12, 60)) + 1)
    total = rows.max() + 1 if len(rows) else 0
    while len(found) < most and left.sum() > 5:
        at = np.flatnonzero(left)
        cells = np.round((v[at] - slopes[:, None] * (u[at] - length / 2)) * 2).astype(int)
        cells -= cells.min()
        wide = cells.max() + 3
        votes = np.bincount((cells + 1 + np.arange(len(slopes))[:, None] * wide).ravel(),
                            minlength=len(slopes) * wide).reshape(len(slopes), -1)
        votes = votes[:, :-2] + votes[:, 1:-1] + votes[:, 2:]
        n, c = np.unravel_index(votes.argmax(), votes.shape)
        k = slopes[n]
        middle = (np.median(v[at][np.abs(cells[n] - c) <= 1]))
        middle -= k * (np.median(u[at][np.abs(cells[n] - c) <= 1]) - length / 2)
        m = middle - k * length / 2
        for _ in range(3):
            near = left & (np.abs(k * u + m - v) < .8)
            if near.sum() < 5 or np.ptp(u[near]) < .2 * length:
                break
            k, m = np.polyfit(u[near], v[near], 1)
        near = left & (np.abs(k * u + m - v) < .8)
        if len(np.unique(rows[near])) < .3 * total:
            break
        found.append((float(k), float(m), near))
        left &= np.abs(k * u + m - v) > 1.2
    return found


def _crossing(sides):
    """Corners from four lines, each a point and a direction."""
    out = []
    for i in range(4):
        (p, d), (q, e) = sides[i - 1], sides[i]
        cross = d[0] * e[1] - d[1] * e[0]
        if abs(cross) < 1e-6 * np.hypot(*d) * np.hypot(*e):
            return None
        s = ((q - p)[0] * e[1] - (q - p)[1] * e[0]) / cross
        out.append(p + s * d)
    return np.array(out)


def _outward(quad, side):
    a, b = quad[side], quad[(side + 1) % 4]
    n = np.array([(b - a)[1], -(b - a)[0]]) / max(1e-6, np.hypot(*(b - a)))
    return n if n @ ((a + b) / 2 - quad.mean(0)) > 0 else -n


def _sides(image, quad, near, far, floor, smooth, paper, deeper=0):
    """Every straight edge along each side, outermost first, as dicts. Rules beside it are left out."""
    ends, ruled = [far + 1] * 4, [False] * 4
    for _ in range(3):                         # A strong rule hides faint edges: look again without it
        out = _straight(image, quad, near + deeper, far, floor, smooth, paper, ends)
        rules = _rules(out)
        ruled = [was or bool(found) for was, found in zip(ruled, rules)]
        if not any(rules):
            break
        ends = [min([end] + [e["at"] - 1.8 for e in found]) for end, found in zip(ends, rules)]
    # A picture found together with a rule beside it starts further in than others
    return [[e for e in side if not any(e is r for r in found) and (e["at"] > -near or was)]
            for side, found, was in zip(out, rules, ruled)]


def _straight(image, quad, near, far, floor, smooth, paper, ends):
    out = []
    for s in range(4):
        a, b, n = quad[s], quad[(s + 1) % 4], _outward(quad, s)
        length = float(np.hypot(*(b - a)))
        u, t, strip = _strip(image, a, b, n, near, far + BEYOND, smooth)
        steps = _steps(strip)
        steps[:, t > ends[s]] = 0              # Only seen to know the page behind a rule
        rows, cols = np.nonzero(_tops(steps, np.maximum(floor, .07 * np.percentile(steps[:, t <= ends[s]], 98))))
        v = _refined(steps, t, rows, cols)
        side = []
        for k, m, near_by in _lines(u[rows], v, rows, length):
            r, c = rows[near_by], cols[near_by]
            window = steps[r[:, None], np.clip(c[:, None] + np.arange(-7, 8), 0, len(t) - 1)].mean(0)
            window = np.maximum(window - min(window[:2].mean(), window[-2:].mean()), 0)
            side.append(dict(
                at=m + k * length / 2, line=(a + n * m, (b - a) / length + n * k),
                share=len(np.unique(r)) / len(u), force=float(np.median(steps[r, c])),
                soft=window.sum() * STEP / max(window.max(), 1e-6) / 2.5066,
                # Colour just inside and outside of the edge, for telling rims from pictures
                tone=lambda d, k=k, m=m, strip=strip, u=u, t=t: _tone(strip, u, t, k, m, d)))
            side[-1]["gap"] = lambda f, e=side[-1], r=np.unique(r), strip=strip, t=t: \
                _gap(strip[r], t, e["at"], f["at"], floor, paper)
        out.append(sorted(side, key=lambda e: -e["at"]))
    return out


def _gap(strip, t, outer, inner, floor, paper):
    """Whether plain page lies just outside the inner of two edges: as further out in each row, or as all around."""
    between, beyond = (t > inner + 1.2) & (t < min(outer - 1, inner + 5)), t > outer + 1.5
    if between.sum() < 3 or beyond.sum() < 4:
        return False
    line = np.median(strip, 0)
    for page in (np.median(strip[:, beyond], 1)[:, None], paper):
        full = np.linalg.norm(line - np.median(page.reshape(-1, 3), 0), axis=1)[t < outer + 4].max()
        away = np.percentile(np.linalg.norm(strip[:, between] - page, axis=2), 65, axis=0)
        bare = away < max(4, .08 * full, 1.6 * floor)
        if (bare[1:] & bare[:-1]).any():
            return True
    return False


def _rules(sides):
    """Edges with plain page before the next clear edge inside: rules, columns and words nearby.

    With the same gap on three sides it is a frame, and belongs to the picture.
    """
    found = []
    for side in sides:
        most = max((e["force"] for e in side), default=0)
        clear = [f for f in side if f["share"] > .45 and f["force"] > .08 * most]
        gaps = [(e, next((e["at"] - f["at"] for f in clear if 2.5 < e["at"] - f["at"] < 26 and e["gap"](f)), None))
                for e in side]
        found.append([(e, g, e["force"] > .15 * most and e["share"] > .6) for e, g in gaps if g])
    frame = lambda g: sum(any(sure and abs(h - g) < max(1, .1 * g) for _, h, sure in side) for side in found) >= 3
    return [[e for e, g, _ in side if not frame(g)] for side in found]


def _tone(strip, u, t, k, m, d):
    """Colour, and its variation along the side, at distance `d` inside an edge."""
    cols = np.clip(np.round((k * u + m - d - t[0]) / STEP).astype(int), 0, strip.shape[1] - 1)
    colours = strip[np.arange(len(u)), cols]
    middle = np.median(colours, 0)
    return middle, float(np.percentile(np.linalg.norm(colours - middle, axis=1), 70))


def _edge(side, sharp):
    """The picture's own edge: the outermost clear one. A shadow's outline is faint and soft."""
    most = max((e["force"] for e in side), default=0)
    clear = [e for e in side if e["share"] > .4 and e["force"] > .6 * most and
             e["soft"] < 1.7 * sharp + .3]
    return clear[0] if clear else side[0] if side else None


def _rim(sides, edges, floor):
    """The deepest pair of edges at one distance on at least three sides: (pairs, depth)."""
    best = None
    pairs = [[(o, i) for o in side for i in side if o["at"] - i["at"] > 1.4 and
              o["at"] > edge["at"] - .8] for side, edge in zip(sides, edges)]
    for depth in sorted({round(o["at"] - i["at"], 1) for p in pairs for o, i in p}):
        slack = max(.8, .12 * depth)
        pick = [min((p for p in side if abs(p[0]["at"] - p[1]["at"] - depth) < slack),
                    key=lambda p: -min(e["share"] for e in p) * p[1]["force"], default=None) for side in pairs]
        sure = [p for p in pick if p]
        if sure and np.median([o["force"] / i["force"] for o, i in sure]) < .15:
            continue                           # Compression ripples beside a strong edge
        shares = [min(o["share"], i["share"]) for o, i in sure]
        if len(sure) < 3 or min(np.mean(shares), np.median(shares)) < .45:
            continue
        tones = [o["tone"](depth / 2) for o, _ in sure]
        colours = np.array([c for c, _ in tones]) * (.5, 1, 1)
        if np.linalg.norm(np.ptp(colours, 0)) > 14 or np.median([v for _, v in tones]) > 1.4 * floor:
            continue                           # A rim has one colour, a picture seldom does
        if best is None or np.mean([i["at"] for _, i in sure]) < best[3] - .5:
            best = pick, depth, len(sure), np.mean([i["at"] for _, i in sure])
    return best


def _steps_at(view, quad):
    """Whether an upright box lies exactly on a change of colour along at least three sides."""
    box = np.round(quad + .5).astype(int)
    if np.abs(quad + .5 - box).max() > .05 or (box[0] != (box[3][0], box[1][1])).any():
        return False
    (x0, y0), (x1, y1) = box[0], box[2]
    pairs = [(view[y0 - 1, x0:x1], view[y0, x0:x1]), (view[y1, x0:x1], view[y1 - 1, x0:x1]),
             (view[y0:y1, x0 - 1], view[y0:y1, x0]), (view[y0:y1, x1], view[y0:y1, x1 - 1])]
    return sum((np.abs(a - b).max(1) > .4).mean() > .8 and np.ptp(a, 0).max() < 1 for a, b in pairs) >= 3


def _line_inside(view, inner, wide):
    """Whether a supposed rim is only the margin before the first line of a chart or table."""
    if inner is None:
        return False
    d = depth(inner + .5, 0, False, (0, 0, view.shape[1], view.shape[0]))
    out, into = (d < -1.2) & (d > 1 - wide), (d > 3) & (d < 5 + wide)
    if min(out.sum(), into.sum()) < 20:
        return False
    a, b = view[out], view[into]
    if np.abs(a.mean(0) - b.mean(0)).max() < 2 and .7 < (a[:, 0].std() + .3) / (b[:, 0].std() + .3) < 1.4:
        return True                            # The same print dots or texture on both sides
    return bool(np.abs(np.median(a, 0) - np.median(b, 0)).max() < 1.5 and
                (np.abs(b - np.median(a, 0)).max(1) < 2).mean() > .5)


def _snapped(sides, quad, floor):
    """The picture's edges near a mark drawn by hand, or None: plain page outside, the picture inside.

    Lines in the picture have more picture outside, and the card around it has plain card inside.
    """
    found = []
    for side in sides:
        most = max((e["force"] for e in side), default=0)
        costs = []
        for e in side:
            page, outside = max((e["tone"](-d) for d in (3, 5)), key=lambda t: t[1])
            within = max(e["tone"](d)[1] for d in (3, 6))
            costs.append((abs(e["at"]) / 10 + 1.5 * (1 - e["share"]) + .5 * (1 - e["force"] / most) +
                          1.5 * np.clip(outside / floor - 1, 0, 1) + .8 * np.clip(2 - within / floor, 0, 1), page, e))
        found.append(costs)
    # The same page lies around all four sides
    fits = lambda page: [min(((c + .8 * min(1, np.linalg.norm(p - page) / 15), e) for c, p, e in costs),
                             key=lambda f: f[0], default=(9, None)) for costs in found]
    picks = min((fits(p) for costs in found for _, p, _ in costs), key=lambda f: sum(min(c, 2.5) for c, _ in f),
                default=[])
    if sum(c < 2.5 for c, _ in picks) < 3:
        return None
    return _crossing([e["line"] if c < 2.5 else (quad[i], quad[(i + 1) % 4] - quad[i])
                      for i, (c, e) in enumerate(picks)])


def _dotted(image, quad):
    """Where the dots of a printed picture begin near `quad`: ([line or None for each side], pitch), or None."""
    from .blend import envelope                # It needs this module
    seen = envelope(image, quad)
    if seen is None:
        return None
    dots, pitch, origin = seen
    q = quad - origin - .5
    lines, gap = [], int(round(pitch / STEP))
    for s in range(4):
        a, b, n = q[s], q[(s + 1) % 4], _outward(q, s)
        length = float(np.hypot(*(b - a)))
        reach = 14 + 3 * pitch
        u, t, strip = _strip(dots, a, b, n, reach + 2 * pitch, reach, 2 * int(max(1, 60 * pitch / length)) + 1)
        noise = np.percentile(strip[:, -2 * gap:], 25)
        low = max(3 * noise, 1, .1 * np.median(strip[:, t < -reach]))
        rows = np.arange(len(u))
        best, at = np.full(len(u), np.inf), np.zeros(len(u))
        for c in range(4 * gap, len(t) - 2 * gap):
            inside = np.median(strip[:, c-4*gap:c-2*gap+1], 1)
            half = (strip[:, c] >= inside / 2) & (strip[:, c+1] < inside / 2)
            edge = half & (strip[:, c-2*gap:c-gap+1].min(1) > low) & \
                (strip[:, c+int(1.6*gap):c+2*gap+1].max(1) < low + .1 * inside)
            step = (strip[:, c] - inside / 2) / np.maximum(strip[:, c] - strip[:, c+1], 1e-6)
            here = t[c] + STEP * step
            use = edge & (np.abs(here) < best)
            best[use], at[use] = np.abs(here[use]), here[use]
        good = np.isfinite(best)
        found = _lines(u[good], at[good], rows[good], length, 3) if good.sum() > .3 * len(u) else []
        found = max(found, key=lambda f: f[2].sum(), default=None)
        found = found if found and found[2].sum() > .6 * len(u) else None
        lines.append(found and (a + n * found[1] + origin + .5, (b - a) / length + n * found[0]))
    return (lines, pitch) if sum(map(bool, lines)) >= 3 else None


def outline(image, quad, loose=False):
    """Measure the picture inside `quad`: dict(quad, inner, radius, oval, soft), or None.

    `quad` is where the print starts, `inner` where the picture inside a rim or keyline starts;
    `radius` and `inside` are the rounding of their corners.
    """
    q = np.asarray(quad, float)
    dotted = _dotted(image, q)
    if dotted is None:
        return _measured(image, q, loose)
    # Nothing but the dots tells a pale sky from paper, and shapes in the picture from its sides
    lines, pitch = dotted
    seen = _crossing([line or (q[i], q[(i + 1) % 4] - q[i]) for i, line in enumerate(lines)])
    if seen is None:
        return _measured(image, q, loose)
    for around, wide in ((q, loose), (seen, not all(lines))):
        exact = _measured(image, around, wide)
        if exact is None or exact["oval"]:
            continue
        near = [exact[k] and np.abs(_apart(np.array(exact[k]), seen)) < .4 * pitch + .3 for k in ("quad", "inner")]
        if any(n is not None and all(n | [not line for line in lines]) for n in near):
            return exact
    if exact is None or exact["oval"]:         # Too pale to see by tone
        exact = dict(quad=seen.tolist(), inner=None, depth=0., radius=0., inside=0., oval=False, soft=.7)
        near = [np.ones(4, bool)]
    own = np.array(exact["quad"])
    sides = [(own[i], own[(i + 1) % 4] - own[i]) if near[0][i] else line or (q[i], q[(i + 1) % 4] - q[i])
             for i, line in enumerate(lines)]
    return dict(exact, quad=_crossing(sides).round(3).tolist(), inner=None, depth=0., radius=0., inside=0.)


def _apart(quad, other):
    """How far the sides of a quad lie outside those of another."""
    return np.array([_outward(other, s) @ ((quad[s] + quad[(s + 1) % 4] - other[s] - other[(s + 1) % 4]) / 2)
                     for s in range(4)])


def _measured(image, quad, loose):
    """The outline by changes of tone and colour alone."""
    q = np.asarray(quad, float)
    w, h = np.hypot(*(q[1] - q[0])), np.hypot(*(q[3] - q[0]))
    short = min(w, h)
    if short < 12:
        return None
    far = float(np.clip(short * (.08 if loose else .035), 11 if loose else 5, 40 if loose else 12))
    near = float(np.clip(short * (.12 if loose else .05), 11 if loose else 6, 60 if loose else 14))
    pad = int(far) + BEYOND
    x0, y0 = np.maximum(0, np.floor(q.min(0)).astype(int) - pad)
    x1, y1 = np.ceil(q.max(0)).astype(int) + pad
    view = lab(image[y0:y1, x0:x1])
    if min(view.shape[:2]) < 8:
        return None
    q = q - (x0, y0) - .5                      # Page corners to pixel centres
    around = np.ones(view.shape[:2], np.uint8)  # Grain of the paper: dots in the print are no grain
    cv2.fillPoly(around, [np.round(q.mean(0) + (q - q.mean(0)) * (1 + 6 / short)).astype(np.int32)], 0)
    change = np.abs(view[:, 1:, 0] - view[:, :-1, 0])
    outside = change[around[:, 1:] > 0]
    grain = float(np.median(outside if outside.size > 50 else change)) * 1.05
    floor = max(2.5, 3.2 * grain)
    apart = np.ones(view.shape[:2], np.uint8)
    cv2.fillPoly(apart, [np.round(q.mean(0) + (q - q.mean(0)) * (1 + 2 * far / short)).astype(np.int32)], 0)
    paper = np.median(view[apart > 0] if apart.sum() > 50 else view.reshape(-1, 3), 0)
    for smooth in (3, 15):                     # Print dots need more averaging along the side
        sides = _sides(view, q, near, far, floor, smooth, paper, 0 if loose else DEEPER)
        if sum(map(bool, sides)) >= 3:
            break
    if loose:
        near_by = _snapped(sides, q, floor)
        exact = None if near_by is None else _measured(image, near_by + (x0, y0) + .5, False)
        if exact:
            return exact
    strongest = [max(side, key=lambda e: e["force"] * e["share"])["soft"] for side in sides if side]
    sharp = max(.6, float(np.median(strongest))) if strongest else 1.
    chosen, inside = [_edge(side, sharp) for side in sides], [None] * 4
    rim = _rim(sides, chosen, floor)
    if rim:
        chosen = [p[0] if p else e for p, e in zip(rim[0], chosen)]
        inside = [p and p[1] for p in rim[0]]
    if loose:                                  # An edge this far from the mark, and no page around it, is a guess
        chosen = [e if e and abs(e["at"]) < 10 else None for e in chosen]
    lines = [e["line"] if e else (q[i], q[(i + 1) % 4] - q[i]) for i, e in enumerate(chosen)]
    found = _crossing(lines)
    if sum(e is not None for e in chosen) < 3 or found is None or \
            np.hypot(*(found - q).T).max() > 1.6 * max(near, far):
        oval = _oval(view, q, floor)
        if oval is None:
            return None
        oval["quad"] = (oval["quad"] + (x0, y0) + .5).round(3).tolist()
        return oval
    size = min(np.hypot(*(found[1] - found[0])), np.hypot(*(found[3] - found[0])))
    inner, depth = None, 0.
    if rim:
        depth = float(rim[1])
        inner = _crossing([e["line"] if e else (lines[i][0] - _outward(q, i) * depth, lines[i][1])
                           for i, e in enumerate(inside)])
        if _line_inside(view, inner, depth):
            rim, inner, depth = None, None, 0.
    soft = np.median([e["soft"] for e in (inside if rim else chosen) if e])
    if not loose and not rim and grain == 0 and _steps_at(view, q):
        found, soft = q, .41                   # Drawn pages have exact edges, however faint
    inside = _corner(view, inner, floor, size - 2 * depth) if rim else 0.
    radius = _corner(view, found, floor, size)
    if rim and abs(radius - inside - depth) > max(3, .5 * depth):
        radius = inside + depth if inside else 0.  # The rim's own outline is often faint
    move = lambda c: None if c is None else (c + (x0, y0) + .5).round(3).tolist()
    return dict(quad=move(found), inner=move(inner), depth=round(depth, 2),
                radius=round(radius, 2), inside=round(inside, 2), oval=False, soft=round(float(np.clip(soft, .3, 4)), 3))


def _corner(view, quad, floor, size):
    """Radius of rounded corners, or 0: where the edge runs on arcs and not on into the corners."""
    soft = cv2.GaussianBlur(view, (0, 0), .8)
    slope = np.sqrt((cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=1) ** 2 +
                     cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=1) ** 2).sum(2)) / 2
    near = lambda p: cv2.remap(slope, np.float32(p[..., 0]), np.float32(p[..., 1]), cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
    radii = np.arange(4, min(.5 * size, 160), .5)
    if not len(radii):
        return 0.
    turn = np.radians([20, 32, 45, 58, 70])
    arcs, straight = [], []
    for i in range(4):
        u, v = quad[i - 1] - quad[i], quad[(i + 1) % 4] - quad[i]
        u, v = u / np.hypot(*u), v / np.hypot(*v)
        along = (1 - np.cos(turn))[:, None] * u + (1 - np.sin(turn))[:, None] * v
        arcs.append(near(quad[i] + radii[:, None, None] * along))
        lines = np.concatenate([np.outer((.08, .16, .26), u), np.outer((.08, .16, .26), v)])
        straight.append(near(quad[i] + radii[:, None, None] * lines))
    arcs, straight = np.median(arcs, 2), np.median(straight, 2)
    score = np.convolve(np.pad(np.median(arcs, 0), 1, "edge"), (.25, .5, .25), "valid") - \
        np.median(straight, 0)
    best = int(score.argmax())
    sure = arcs[:, best] > np.maximum(floor * .5, 1.8 * straight[:, best])
    if sure.sum() < 3:
        return 0.
    # Outside the arc there must be paper, not more of the picture.
    r, paper = radii[best], 0
    for i in range(4):
        u, v = quad[i - 1] - quad[i], quad[(i + 1) % 4] - quad[i]
        u, v = u / np.hypot(*u), v / np.hypot(*v)
        spots = [quad[i] + 1.3 * r * a - k * b for a, b, k in ((u, v, 2.5), (v, u, 2.5), (u, v, 3))]
        spots = np.float32(spots + [quad[i] + k * r * (u + v) for k in (.1, .14, .18, .4, .5, .6)])
        seen = cv2.remap(soft, spots[None, :, 0], spots[None, :, 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)[0].reshape(3, 3, -1)
        out, wedge, inside = np.median(seen, 1)
        paper += np.abs(wedge - out).max() < .5 * np.abs(inside - out).max() + 1
    return float(r) if paper >= 3 else 0.


def _oval(view, quad, floor):
    """An ellipse that touches the four sides."""
    c = quad.mean(0)
    u, v = (quad[1] - quad[0]) / 2, (quad[3] - quad[0]) / 2
    angle = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    rim = np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v
    t = np.arange(.82, 1.1, .5 / max(8, min(np.hypot(*u), np.hypot(*v))), dtype=np.float32)
    p = c + t[None, :, None] * rim[:, None]
    strip = cv2.remap(view, np.float32(p[..., 0]), np.float32(p[..., 1]), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    steps = _steps(strip)
    tops = _tops(steps, np.maximum(floor, .4 * steps.max(1))[:, None])
    good = tops.any(1)
    if good.mean() < .6:
        return None
    last = tops.shape[1] - 1 - tops[:, ::-1].argmax(1)
    at = np.median(t[last[good]])
    if (np.abs(t[last[good]] - at) * min(np.hypot(*u), np.hypot(*v)) < 1.6).mean() < .7:
        return None
    box = np.array([c - at * u - at * v, c + at * u - at * v, c + at * u + at * v, c - at * u + at * v])
    return dict(quad=box, inner=None, radius=0., depth=0., inside=0., oval=True, soft=.8)


def depth(quad, radius, oval, box):
    """Signed distance to the outline for every pixel of `box`, positive inside."""
    x0, y0, x1, y1 = box
    q = np.asarray(quad, np.float64)
    x = np.arange(x0, x1, dtype=np.float32)[None] + .5
    y = np.arange(y0, y1, dtype=np.float32)[:, None] + .5
    if oval:
        c, u, v = q.mean(0), (q[1] - q[0]) / 2, (q[3] - q[0]) / 2
        back = np.linalg.inv(np.array([u, v]))
        px, py = x - np.float32(c[0]), y - np.float32(c[1])
        a = px * np.float32(back[0, 0]) + py * np.float32(back[1, 0])
        b = px * np.float32(back[0, 1]) + py * np.float32(back[1, 1])
        r = np.sqrt(a * a + b * b) + 1e-6
        gx, gy = (a * back[0, 0] + b * back[0, 1]) / r, (a * back[1, 0] + b * back[1, 1]) / r
        return ((1 - r) / np.maximum(np.sqrt(gx * gx + gy * gy), 1e-6)).astype(np.float32)
    low, over = None, None
    for s in range(4):
        n = _outward(q, s)
        d = np.float32(n @ q[s]) - (x * np.float32(n[0]) + y * np.float32(n[1]))
        low = d if low is None else np.minimum(low, d)
        e = np.maximum(radius - d, 0) ** 2
        over = e if over is None else over + e
    return np.where(low < radius, radius - np.sqrt(over), low).astype(np.float32)
