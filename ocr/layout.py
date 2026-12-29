"""Turn OCR lines into words, lines and paragraphs with accurate quads."""
import numpy as np

from . import geometry as geo
from . import shaping
from . import typography as typo
from .catalog import CHARS, catalog


def _region(id, level, text, quad, confidence, parent=None, children=(), align="left", sag=0.0):
    return dict(id=id, level=level, text=text, quad=[[round(float(v), 2) for v in p] for p in quad],
                angle=round(geo.angle(quad), 2), confidence=round(float(confidence), 4),
                parent=parent, children=list(children), align=align, mode="image",
                sag=round(float(sag), 3))


def _pad(quad, shape):
    """Add a little air so the box does not touch the ink."""
    w, h = geo.size(quad)
    air = max(1.0, h * .06)
    grown = geo.sub_quad(quad, -air, -air, w + air, h + air)
    inside = (grown.min(0) >= 0).all() and (grown.max(0) <= (shape[1], shape[0])).all()
    return grown if inside else np.asarray(quad)


def straighten(image, lines):
    """Rebuild each OCR box from its ink, along a direction the page agrees on."""
    found = []
    for line in lines:
        hindi = shaping.shaped(line.text)
        result = typo.refine(image, line.quad, hindi)
        if result is not None:
            again = typo.refine(image, geo.bound(result[0], result[1]), hindi)
            result = again if again and (again[3] or not result[3]) else result
        found.append(result)
    angle = lambda d: np.degrees(np.arctan2(d[1], d[0]))
    sure = [(r[1], np.ptp(r[0] @ r[1])) for r in found if r and r[2]]
    rough = [geo.bound(r[0], r[1]) for r in found if r and r[2]]
    vanishing = geo.vanishing_point(rough) if len(rough) >= 2 else None
    out = []
    sags = [r[3] if r else 0.0 for r in found]
    for line, result in zip(lines, found):
        if result is None:
            out.append(np.asarray(line.quad, float))
            continue
        points, direction, reliable, _ = result
        turn = lambda d: abs((angle(d) - angle(direction) + 180) % 360 - 180)
        if vanishing is not None:
            shared = geo.towards(points.mean(0), vanishing, direction)
            use = vanishing if turn(shared) < 3 else None
            out.append(_pad(geo.bound(points, shared if use is not None else direction, use),
                            image.shape))
            continue
        if not reliable:
            peers = [(w, d) for d, w in sure if turn(d) < 4]
            if peers:
                direction = sum(w * d for w, d in peers)
                direction = direction / np.hypot(*direction)
        out.append(_pad(geo.bound(points, direction), image.shape))
    return out, sags, vanishing


def _group(quads, looks):
    """Join lines that share angle, size and column, and follow each other closely."""
    n = len(quads)
    if not n:
        return []
    size = [geo.size(q) for q in quads]
    angles = np.array([geo.angle(q) for q in quads])
    centres = np.array([q.mean(0) for q in quads])
    after, before = {}, {}
    pairs = []
    for i in range(n):
        u = np.array([np.cos(np.radians(angles[i])), np.sin(np.radians(angles[i]))])
        v = np.array([-u[1], u[0]])
        for j in range(n):
            if i == j or abs((angles[i] - angles[j] + 180) % 360 - 180) > 3:
                continue
            a, b = looks[i], looks[j]
            if max(a["size"], b["size"]) > 1.22 * min(a["size"], b["size"]):
                continue
            if np.abs(a["ink"] - b["ink"]).max() > 70:
                continue
            drop = (centres[j] - centres[i]) @ v
            if not .6 * a["size"] < drop < 2.0 * a["size"]:
                continue
            si, sj = quads[i] @ u, quads[j] @ u
            shared = min(si.max(), sj.max()) - max(si.min(), sj.min())
            if shared < .6 * min(size[i][0], size[j][0]):
                continue
            edge = min(abs(si.min() - sj.min()), abs(si.max() - sj.max()),
                       abs(si.mean() - sj.mean()))
            if edge > 2.5 * a["size"]:
                continue
            pairs.append((drop, i, j))
    for _, i, j in sorted(pairs):
        if i not in after and j not in before:
            after[i], before[j] = j, i
    groups = []
    for i in range(n):
        if i in before:
            continue
        chain = [i]
        while chain[-1] in after:
            chain.append(after[chain[-1]])
        # A clearly larger gap starts a new paragraph.
        start = 0
        v = None
        drops = []
        for a, b in zip(chain, chain[1:]):
            v = np.array([-np.sin(np.radians(angles[a])), np.cos(np.radians(angles[a]))])
            drops.append((centres[b] - centres[a]) @ v)
        typical = np.median(drops) if drops else 0
        for k, d in enumerate(drops):
            if d > 1.35 * typical:
                groups.append(chain[start:k+1])
                start = k + 1
        groups.append(chain[start:])
    return groups


def alignment(quads):
    if len(quads) < 2:
        return "left"
    a = np.radians(np.mean([geo.angle(q) for q in quads]))
    u = np.array([np.cos(a), np.sin(a)])
    lefts = np.array([(q @ u).min() for q in quads])
    rights = np.array([(q @ u).max() for q in quads])
    height = np.median([geo.size(q)[1] for q in quads])
    body_left = lefts[1:] if len(quads) > 2 else lefts     # The first line may be indented
    body_right = rights[:-1] if len(quads) > 2 else rights  # The last line may be short
    left, right = np.ptp(body_left) < .45 * height, np.ptp(body_right) < .45 * height
    middle = np.ptp(lefts + rights) / 2 < .45 * height
    if left and right:
        return "justify" if len(quads) > 2 else "left"
    if left:
        return "left"
    if middle:
        return "center"
    return "right" if right else "left"


def build(image, lines):
    """Return regions for all three levels, plus the vanishing point if there is one."""
    lines = [l for l in lines if l.text.strip()]
    if not lines:
        return [], None
    quads, sags, vanishing = straighten(image, lines)
    regions, looks = [], []
    rows = [catalog.row[f.id] for f in catalog.offered()]
    typical = np.nanmedian(catalog.metrics[rows][:, :, 0], 0)
    widths = dict(zip(CHARS, typical))
    for i, (line, quad, sag) in enumerate(zip(lines, quads, sags)):
        m = typo.measure(image, quad, line.text, sag)
        if shaping.shaped(line.text):
            widths |= {c: shaping.measure(c, catalog.hindi())[0] for t in line.text.split()
                       if shaping.shaped(t) for c in shaping.clusters(t) if c not in widths}
        fixed = typo.restore_spaces(m, widths)
        if fixed != line.text:
            line.text = fixed
            m = typo.measure(image, quad, fixed, sag)
        if typo.small_caps(m):                 # OCR reports small capitals as capitals
            line.text = " ".join(w[0] + w[1:].lower() for w in line.text.split())
            for word, text in zip(m.words, line.text.split()):
                word.text = text
        words = []
        for k, word in enumerate(m.words):
            box = geo.sub_quad(quad, word.x0, word.top, word.x1, word.bottom, sag)
            words.append(_region(f"l{i}w{k}", "word", word.text, _pad(box, image.shape),
                                 line.confidence, f"l{i}"))
        looks.append(dict(size=_body(m), ink=m.ink))
        regions.append((_region(f"l{i}", "line", line.text, quad, line.confidence,
                                children=[w["id"] for w in words], sag=sag), words))
    result = []
    for number, group in enumerate(_group(quads, looks)):
        members = [regions[i][0] for i in group]
        align = alignment([quads[i] for i in group])
        for member in members:
            member["parent"], member["align"] = f"p{number}", "left"
        u = np.mean([q[1] - q[0] for q in (quads[i] for i in group)], 0)
        quad = geo.bound(np.concatenate([quads[i] for i in group]), u / np.hypot(*u), vanishing)
        result.append(_region(f"p{number}", "paragraph", "\n".join(m["text"] for m in members),
                              quad, np.mean([m["confidence"] for m in members]),
                              children=[m["id"] for m in members], align=align,
                              sag=np.median([m["sag"] for m in members])))
    for line, words in regions:
        result += [line, *words]
    return result, vanishing


def _body(line):
    """Text size that does not depend on whether a line has ascenders or descenders."""
    row = (line.alpha > .5).sum(1).astype(float)
    if not row.any():
        return line.height
    words = [w for w in line.words if len(w.text) > 1] or line.words
    if not words:
        return line.height
    if shaping.shaped(line.text):              # Signs above and below decide the height
        ends = np.array([shaping.measure(w.text, catalog.hindi())[3:5] for w in words])
        if np.isfinite(ends).any():
            return (max(w.bottom for w in words) - min(w.top for w in words)) / \
                (np.nanmax(ends[:, 0]) - np.nanmin(ends[:, 1]))
    up = any(c.isupper() or c.isdigit() or c in "bdfhklt" for w in words for c in w.text)
    down = any(c in "gjpqy" for w in words for c in w.text)
    tall = max(w.bottom for w in words) - min(w.top for w in words)
    return tall / ({(1, 1): .92, (1, 0): .70, (0, 1): .68, (0, 0): .47}[up, down])
