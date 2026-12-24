"""Quads, homographies and the shared vanishing point of a photographed page."""
import cv2
import numpy as np


def as_quad(points):
    quad = np.asarray(points, np.float64)
    if quad.shape != (4, 2) or not np.isfinite(quad).all():
        raise ValueError("The text box needs four corners.")
    turns = [_turn(quad[i], quad[(i+1) % 4], quad[(i+2) % 4]) for i in range(4)]
    if min(turns) <= 0:
        raise ValueError("The text box is folded or flipped.")
    width, height = size(quad)
    if width < 2 or height < 2:
        raise ValueError("The text box is too small.")
    return quad


def _turn(a, b, c):
    return (b[0]-a[0]) * (c[1]-b[1]) - (b[1]-a[1]) * (c[0]-b[0])


def size(quad):
    """Width and height of the quad's rectified rectangle."""
    q = np.asarray(quad, np.float64)
    side = lambda a, b: float(np.hypot(*(q[a] - q[b])))
    return (side(1, 0) + side(2, 3)) / 2, (side(3, 0) + side(2, 1)) / 2


def rect(width, height):
    return np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float64)


def homography(quad, scale=1.0):
    """Map rectified coordinates (multiplied by scale) to the page."""
    w, h = size(quad)
    return cv2.getPerspectiveTransform((rect(w, h) * scale).astype(np.float32),
                                       np.asarray(quad, np.float32))


def project(matrix, points):
    pts = np.asarray(points, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(matrix, np.float64)).reshape(-1, 2)


def curve(x, width, sag):
    """Vertical offset of a curved baseline: zero at both ends, `sag` in the middle."""
    u = np.clip(np.asarray(x, np.float64) / width, -.25, 1.25)
    return 4 * sag * u * (1 - u)


def sub_quad(quad, x0, y0, x1, y1, sag=0.0):
    """Part of a quad given by a rectangle in its rectified space."""
    a, b = curve([x0, x1], size(quad)[0], sag)
    return project(homography(quad), [[x0, y0 + a], [x1, y0 + b], [x1, y1 + b], [x0, y1 + a]])


def rectify(image, quad, pad=0, scale=1.0, sag=0.0):
    """Straighten a quad. Returns the crop with `pad` rectified pixels around it."""
    w, h = size(quad)
    if sag:
        shape = (max(1, round((h + 2*pad) * scale)), max(1, round((w + 2*pad) * scale)))
        yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
        x, y = (xx + .5) / scale - pad, (yy + .5) / scale - pad
        points = project(homography(quad), np.stack([x, y + curve(x, w, sag)], -1)) - .5
        maps = points.astype(np.float32).reshape(*shape, 2)
        return cv2.remap(image, maps, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    shift = np.array([[1, 0, -pad*scale], [0, 1, -pad*scale], [0, 0, 1]], np.float64)
    matrix = homography(quad, scale) @ shift
    out = (max(1, round((w + 2*pad) * scale)), max(1, round((h + 2*pad) * scale)))
    # Pixel centres sit at +0.5 on both sides.
    half = lambda s: np.array([[1, 0, s], [0, 1, s], [0, 0, 1]], np.float64)
    matrix = half(-.5) @ matrix @ half(.5)
    return cv2.warpPerspective(image, matrix, out, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)


def angle(quad):
    q = np.asarray(quad)
    dx, dy = (q[1] + q[2] - q[0] - q[3]) / 2
    return float(np.degrees(np.arctan2(dy, dx)))


def bbox(quad, shape, pad=0):
    """Integer x0, y0, x1, y1 around a quad, clipped to an image shape."""
    q = np.asarray(quad)
    x0, y0 = np.floor(q.min(0) - pad).astype(int)
    x1, y1 = np.ceil(q.max(0) + pad).astype(int)
    return max(0, x0), max(0, y0), min(shape[1], x1), min(shape[0], y1)


def fill(shape, quads, offset=(0, 0)):
    mask = np.zeros(shape[:2], np.uint8)
    for quad in quads:
        cv2.fillConvexPoly(mask, np.round(np.asarray(quad) - offset).astype(np.int32), 255)
    return mask


def overlap(a, b):
    """Intersection area as a share of the smaller quad."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    area = cv2.intersectConvexConvex(a, b)[0]
    return area / max(1e-6, min(cv2.contourArea(a), cv2.contourArea(b)))


def vanishing_point(quads):
    """Find where the lines of a photographed page converge.

    Returns a homogeneous point, or None when lines are as well explained as parallel.
    """
    mids = [((q[0]+q[3])/2, (q[1]+q[2])/2) for q in np.asarray(quads, np.float64)]
    mids = [(a, b) for a, b in mids if np.hypot(*(b-a)) > 40]
    if len(mids) < 2:
        return None
    a, b = (np.array(m) for m in zip(*mids))
    centre, spread = np.concatenate([a, b]).mean(0), np.concatenate([a, b]).std()
    a, b = (a - centre) / spread, (b - centre) / spread
    mid, vec = (a + b) / 2, b - a
    length = np.hypot(*vec.T)
    # Double angles average directions that wrap around.
    theta = .5 * np.arctan2((length*2 * 2*vec[:, 0]*vec[:, 1] / length**2).sum(),
                            (length*2 * (vec[:, 0]**2 - vec[:, 1]**2) / length**2).sum())
    u = np.array([np.cos(theta), np.sin(theta)])
    v = np.array([-u[1], u[0]])
    slope = (vec @ v) / (vec @ u)
    if np.abs(slope).max() > .5:
        return None
    # Lines through a common point: slope is linear in position across the lines.
    # slope * (X - x) = Y - y  ->  slope = p + q*y + r*(slope*x)
    y, x = mid @ v, mid @ u
    design = np.stack([np.ones_like(y), y, slope * x], 1)
    weight = length.copy()
    flat = (slope * length).sum() / length.sum()
    for _ in range(8):
        w = np.sqrt(weight)[:, None]
        coef = np.linalg.lstsq(design[:, :2] * w, slope * w[:, 0], rcond=None)[0]
        error = slope - design[:, :2] @ coef
        limit = 2.5 * np.median(np.abs(error)) + 1e-4
        weight = length * np.minimum(1, limit / np.maximum(np.abs(error), 1e-9))
    spread_y = np.ptp(y)
    few = len(mids) < 4                        # Without spare lines, ask for a clear difference
    if spread_y < (.2 if few else .5) or abs(coef[1] * spread_y) < np.radians(.7 if few else .6):
        return None
    before = np.average(np.abs(slope - flat), weights=length)
    if not few and np.average(np.abs(error), weights=length) > .4 * before:
        return None
    # slope(y) = p + q*y vanishes towards X with 1/X = -q near the page centre.
    p, q = coef
    if abs(q) < 1e-9:
        return None
    direction = -1 / q
    point = u * direction + v * (p * direction)
    world = point * spread + centre
    return np.array([world[0], world[1], 1.0])


def towards(point, vanishing, fallback):
    """Unit reading direction at a point."""
    if vanishing is None:
        return fallback
    d = vanishing[:2] / vanishing[2] - point
    d = d / np.hypot(*d)
    return d if d @ fallback >= 0 else -d


def _meet(p, d, q, e):
    t = np.linalg.solve(np.array([d, -e]).T, q - p)
    return p + d * t[0]


def bound(points, direction, vanishing=None):
    """Tightest quad around points, with top and bottom edges following the page lines."""
    points = np.asarray(points, np.float64)
    u = np.asarray(direction, np.float64)
    v = np.array([-u[1], u[0]])
    across, along = points @ v, points @ u
    left, right = u * along.min(), u * along.max()
    edges = []
    for sign in (-1, 1):
        # The outermost edge has every other point on its inner side.
        best = None
        for i in np.argsort(sign * across)[::-1][:12]:
            d = towards(points[i], vanishing, u)
            n = np.array([-d[1], d[0]])
            worst = (sign * ((points - points[i]) @ n)).max()
            if best is None or worst < best[0]:
                best = (worst, points[i] + n * sign * max(0, worst), d)
        edges.append(best[1:])
    (tp, td), (bp, bd) = edges
    return np.array([_meet(tp, td, left, v), _meet(tp, td, right, v),
                     _meet(bp, bd, right, v), _meet(bp, bd, left, v)])
