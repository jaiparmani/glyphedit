"""The object model shared by every kind of thing on a page."""
from dataclasses import asdict, dataclass, field

import numpy as np

TYPES = ("text", "image", "vector", "annotation", "drawing", "page")
FITS = ("contain", "cover", "stretch", "original", "custom")
FULL = [0.0, 0.0, 1.0, 1.0]


@dataclass
class PageObject:
    """Something on a page. Quads are page pixels: top-left, top-right, bottom-right, bottom-left."""
    id: str
    type: str
    page: int
    quad: list
    origin: str                     # native, vision, manual or added
    z: int = 0
    visible: bool = True
    modified: bool = False
    locked: str | None = None       # Why it can not be edited
    base_quad: list | None = None   # Where it was in the source
    crop: list = field(default_factory=lambda: list(FULL))
    fit: str = "custom"
    flip_h: bool = False
    flip_v: bool = False
    opacity: float = 1.0
    blend: bool = True              # Print a new picture like the rest of a scanned page
    blends: bool = False            # Whether `blend` makes a difference here
    asset: str | None = None        # Replacement picture, if any
    source: dict = field(default_factory=dict)
    digest: str | None = None       # Equal for repeated uses of one picture
    repeats: int = 1
    confidence: float | None = None
    kind: str | None = None         # photo or graphic, for pictures found on scans
    label: str = ""
    stroke: dict | None = None      # Drawings: points, color, width

    def public(self):
        return asdict(self)


def affine(quad):
    """3x3 matrix from the unit square (y down) to a parallelogram given by its corners."""
    q = np.asarray(quad, float)
    return np.array([[*(q[1] - q[0]), 0], [*(q[3] - q[0]), 0], [*q[0], 1]])


def apply(points, matrix):
    """Row vectors times a 3x3 matrix, as in the PDF specification."""
    p = np.asarray(points, float)
    return p @ matrix[:2, :2] + matrix[2, :2]


def tidy(quad):
    """The nearest parallelogram. Pictures can turn and slant but not follow perspective."""
    q = np.asarray(quad, float).reshape(4, 2)
    middle, u, v = q.mean(0), (q[1] + q[2] - q[0] - q[3]) / 4, (q[3] + q[2] - q[0] - q[1]) / 4
    return np.array([middle - u - v, middle + u - v, middle + u + v, middle - u + v])


def sides(quad):
    q = np.asarray(quad, float)
    return float(np.hypot(*(q[1] - q[0]))), float(np.hypot(*(q[3] - q[0])))


def fit_crop(fit, aspect, quad):
    """The part of a picture, as fractions, that a fitting rule shows in a frame.

    `aspect` is width / height of the picture. Contain reaches outside 0..1 on one axis.
    """
    w, h = sides(quad)
    if fit in ("stretch", "original") or not w or not h:
        return list(FULL)
    ratio = (w / h) / aspect                   # Above 1: the frame is wider than the picture
    if (ratio > 1) == (fit == "contain"):
        return [.5 - ratio / 2, 0.0, .5 + ratio / 2, 1.0]
    return [0.0, .5 - .5 / ratio, 1.0, .5 + .5 / ratio]


def placement(quad, crop, flip_h=False, flip_v=False):
    """3x3 matrix from picture fractions (y down) to the page, so that `crop` fills `quad`."""
    x0, y0, x1, y1 = crop
    if flip_h:
        x0, x1 = x1, x0
    if flip_v:
        y0, y1 = y1, y0
    into = np.array([[1 / (x1 - x0), 0, 0], [0, 1 / (y1 - y0), 0],
                     [-x0 / (x1 - x0), -y0 / (y1 - y0), 1]])
    return into @ affine(quad)
