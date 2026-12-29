"""The PaddleOCR models in ONNX form, without PaddlePaddle.

`steps` holds all the work around the models as a generator: it yields (model name, input) and
receives that model's output. onnxruntime drives it here, and onnxruntime-web in the browser.
"""
import gc
import os
import threading
from pathlib import Path

import cv2
import numpy as np

from ..catalog import ROOT
from ..interfaces import OcrLine
from . import hindi
from .lines import settle, upright

MODELS = Path(os.environ.get("GLYPHEDIT_MODELS", ROOT / "models"))
HOSTED = os.environ.get("GLYPHEDIT_HOSTED") == "1"
MEAN = np.float32([.485, .456, .406])
SPREAD = np.float32([.229, .224, .225])
EDGE = 96                                      # Overlap of tiles on each side, a multiple of 32
THRESHOLD, KEEP, GROW = .3, .6, 1.5            # PaddleOCR's own pipeline settings


def normal(image):
    """BGR, as the models were trained, scaled and channels first."""
    out = (image[:, :, ::-1].astype(np.float32) / 255 - MEAN) / SPREAD
    return np.ascontiguousarray(out.transpose(2, 0, 1)[None])


def blank(part):
    """Whether a part of a page shows only paper, with its grain and compression noise."""
    soft = cv2.GaussianBlur(cv2.cvtColor(part, cv2.COLOR_RGB2GRAY), (0, 0), 1.5)
    # Leave out slow changes such as shadows, which are paper too.
    flat = soft.astype(np.float32) - cv2.blur(soft, (65, 65))
    return bool(np.ptp(np.percentile(flat, (.05, 99.95))) < 24)


def detect(image, tile):
    """Where the text is, 0..1 for each pixel. A generator like `steps`.

    The memory detection needs grows with the area it sees at once: about 1 GB for 1600 px. With
    `tile`, a large page is looked at in overlapping squares, and only their inner part is used.
    """
    h, w = image.shape[:2]
    if not tile or max(h, w) <= tile:
        return (yield "det", normal(image))[0, 0]
    heat = np.zeros((h, w), np.float32)
    (tall, rows), (wide, columns) = spread(h, tile), spread(w, tile)
    for y in rows:
        for x in columns:
            part = image[y:y+tall, x:x+wide]
            # Shown nothing but paper grain, the model finds text everywhere.
            seen = np.zeros(part.shape[:2], np.float32) if blank(part) else \
                (yield "det", normal(part))[0, 0]
            top, left = EDGE if y else 0, EDGE if x else 0
            heat[y+top:y+tall, x+left:x+wide] = seen[top:, left:]
    return heat


def spread(side, most):
    """The size of tiles up to `most` that just cover a side with their overlap, and their starts."""
    if side <= most:
        return side, [0]
    count = int(np.ceil((side - 2 * EDGE) / (most - 2 * EDGE)))
    size = int(np.ceil((side + (count - 1) * 2 * EDGE) / count / 32)) * 32
    return size, sorted({min(i * (size - 2 * EDGE), side - size) for i in range(count)})


def steps(image, characters, limit=4000, tile=None):
    """Read a page. Text is detected at up to `limit` pixels on the long side.

    `characters` lists the alphabet of each recogniser, "rec" and "hindi".
    """
    h, w = image.shape[:2]
    scale = min(1.0, limit / max(h, w))
    if min(h, w) * scale < 64:
        scale = 64 / min(h, w)
    size = [max(32, round(int(side * scale) / 32) * 32) for side in (w, h)]
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < .5
                       else cv2.INTER_LINEAR)
    heat = yield from detect(small, tile)
    lines, faint = [], []
    sure, weak = boxes(heat, w, h)
    for k, quad in enumerate(in_order(sure) + weak):
        crop = cut(image, quad)
        flip = (yield "ori", normal(cv2.resize(crop, (160, 80))))[0]
        turned = bool(flip[1] > flip[0])
        text, score, _ = yield from recognise(np.rot90(crop, 2) if turned else crop, characters)
        (lines if k < len(sure) else faint).append(OcrLine(text, score, upright(quad, turned)))
    lines = yield from _chosen(hindi.pick(image, lines), characters)
    if faint:
        lines = hindi.insert(lines, (yield from _chosen(hindi.only(image, faint), characters)))
    again, answer = settle(image, lines), None
    while True:
        try:
            crop = again.send(answer)
        except StopIteration as done:
            return done.value
        answer = (yield from recognise(crop, characters))[:2]


def _chosen(work, characters):
    answer = None
    while True:
        try:
            name, crop = work.send(answer)
        except StopIteration as done:
            return done.value
        answer = yield from recognise(crop, characters, name)


def recognise(crop, characters, name="rec"):
    """Returns the text, its certainty and (character, certainty, place from 0 to 1) of each letter."""
    h, w = crop.shape[:2]
    wide = min(3200, int(np.ceil(48 * w / h)))
    small = cv2.resize(crop, (max(1, wide), 48)).astype(np.float32)[:, :, ::-1] / 127.5 - 1
    padded = np.zeros((1, 3, 48, max(320, wide)), np.float32)
    padded[0, :, :, :wide] = small.transpose(2, 0, 1)
    odds = (yield name, padded)[0]
    best, sure = odds.argmax(1), odds.max(1)
    keep = (best != 0) & np.r_[True, best[1:] != best[:-1]]     # CTC: 0 is blank
    known = characters[name]
    place = (np.flatnonzero(keep) + .5) * padded.shape[3] / len(best) / wide
    letters = [(known[i - 1], float(p), min(1.0, float(x))) for i, p, x in zip(best[keep], sure[keep], place)]
    text = "".join(c for c, _, _ in letters).strip()
    return text, float(sure[keep].mean()) if keep.any() else 0.0, letters


def boxes(heat, width, height):
    """Quads around the detected blobs, in page pixels (differentiable binarisation).

    Returns the clear ones, and long ones that are too faint for anything but Hindi.
    """
    contours, _ = cv2.findContours((heat > THRESHOLD).astype(np.uint8), cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    scale = np.array([width / heat.shape[1], height / heat.shape[0]])
    found, faint = [], []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:1000]:
        centre, size, angle = cv2.minAreaRect(contour)
        if min(size) < 3:
            continue
        corners = cv2.boxPoints((centre, size, angle))
        x0, y0 = np.maximum(np.floor(corners.min(0)).astype(int), 0)
        x1, y1 = np.ceil(corners.max(0)).astype(int) + 1
        part = heat[y0:y1, x0:x1]
        mask = np.zeros(part.shape, np.uint8)
        cv2.fillPoly(mask, [(corners - (x0, y0)).astype(np.int32)], 1)
        clear = cv2.mean(part, mask)[0]
        if clear < (hindi.WEAK if max(size) > 4 * min(size) else KEEP):
            continue
        # The model finds the middle of each line; grow it back to the full letters.
        grow = size[0] * size[1] * GROW / (2 * (size[0] + size[1]))
        quad = cv2.boxPoints((centre, (size[0] + 2 * grow, size[1] + 2 * grow), angle))
        quad = quad[np.argsort(quad[:, 0], kind="stable")]
        left, right = quad[:2], quad[2:]
        left, right = left[np.argsort(left[:, 1])], right[np.argsort(right[:, 1])]
        quad = np.array([left[0], right[0], right[1], left[1]]) * scale
        (found if clear >= KEEP else faint).append(np.clip(np.round(quad), 0, (width, height)))
    return found, faint


def in_order(quads):
    """Top to bottom, and left to right within a row."""
    quads = sorted(quads, key=lambda q: (q[0][1], q[0][0]))
    for i in range(len(quads) - 1):
        for j in range(i, -1, -1):
            if abs(quads[j+1][0][1] - quads[j][0][1]) < 10 and quads[j+1][0][0] < quads[j][0][0]:
                quads[j], quads[j+1] = quads[j+1], quads[j]
            else:
                break
    return quads


def cut(image, quad):
    """The text inside a quad, turned so that it runs along the width."""
    side = lambda a, b: np.linalg.norm(quad[a] - quad[b])
    w = max(1, int(max(side(0, 1), side(2, 3))))
    h = max(1, int(max(side(0, 3), side(1, 2))))
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32),
                                         np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    crop = cv2.warpPerspective(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE,
                               flags=cv2.INTER_CUBIC)
    return np.rot90(crop) if h >= 1.5 * w else crop


def characters():
    main = (MODELS / "characters.txt").read_text("utf-8").split("\n") + [" "]
    return {"rec": main, "hindi": hindi.characters()}


def session(name, options=None):
    import onnxruntime
    options = options or onnxruntime.SessionOptions()
    options.log_severity_level = 3
    return onnxruntime.InferenceSession(str(MODELS / f"{name}.onnx"), options,
                                        providers=["CPUExecutionProvider"])


class HindiReader:
    """The Devanagari recogniser alone, beside an engine that runs its models differently."""

    def __init__(self):
        self._model, self._known = session("hindi"), {"hindi": hindi.characters()}

    def __call__(self, crop):
        work = recognise(crop, self._known, "hindi")
        _, value = next(work)
        try:
            work.send(self._model.run(None, {"x": value})[0])
        except StopIteration as done:
            return done.value


def give_back():
    """Return freed memory to the system. Linux otherwise keeps it, and small servers run out."""
    gc.collect()                               # Pages caught in reference cycles, about 30 MB each
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (ImportError, OSError, AttributeError):
        pass


NAMES = "det", "ori", "rec", "hindi"


class OnnxEngine:
    """Needs the files made by tools/convert_models.py, or tools/fetch_models.py."""
    name = "paddleocr-onnx"

    def __init__(self):
        self._lock, self._sessions, self._characters = threading.Lock(), {}, None

    def load(self, names=("det",) if HOSTED else NAMES):
        """The models of these names. A small server keeps no others in memory."""
        with self._lock:
            if HOSTED and set(self._sessions) - set(names):
                self._sessions.clear()         # Before the others are loaded
                give_back()
            for name in names:
                if name not in self._sessions:
                    import onnxruntime
                    options = onnxruntime.SessionOptions()
                    if HOSTED:                 # Give memory back after every page
                        options.enable_cpu_mem_arena = options.enable_mem_pattern = False
                    self._sessions[name] = session(name, options)
            return dict(self._sessions)

    def _run(self, name, value):
        # Hindi joins the other recognisers only on pages that may need it.
        group = NAMES
        if HOSTED:
            group = ("det",) if name == "det" else \
                NAMES[1:] if name == "hindi" or "hindi" in self._sessions else ("ori", "rec")
        return self.load(group)[name].run(None, {"x": value})[0]

    def read(self, image):
        self._characters = self._characters or characters()
        work, answer = steps(image, self._characters, *((1600, 640) if HOSTED else (4000,))), None
        while True:
            try:
                name, value = work.send(answer)
            except StopIteration as done:
                if HOSTED:
                    with self._lock:
                        self._sessions.clear()  # Half of all the memory in use between pages
                    give_back()
                return done.value
            answer = self._run(name, value)
