"""The PaddleOCR models in ONNX form, without PaddlePaddle.

`steps` holds all the work around the models as a generator: it yields (model name, input) and
receives that model's output. onnxruntime drives it here, and onnxruntime-web in the browser.
"""
import os
import threading
from pathlib import Path

import cv2
import numpy as np

from ..catalog import ROOT
from ..interfaces import OcrLine
from .lines import join, upright

MODELS = Path(os.environ.get("GLYPHEDIT_MODELS", ROOT / "models"))
MEAN = np.float32([.485, .456, .406])
SPREAD = np.float32([.229, .224, .225])
THRESHOLD, KEEP, GROW = .3, .6, 1.5            # PaddleOCR's own pipeline settings


def normal(image):
    """BGR, as the models were trained, scaled and channels first."""
    out = (image[:, :, ::-1].astype(np.float32) / 255 - MEAN) / SPREAD
    return np.ascontiguousarray(out.transpose(2, 0, 1)[None])


def steps(image, characters, limit=4000):
    """Read a page. Text is detected at up to `limit` pixels on the long side."""
    h, w = image.shape[:2]
    scale = min(1.0, limit / max(h, w))
    if min(h, w) * scale < 64:
        scale = 64 / min(h, w)
    size = [max(32, round(int(side * scale) / 32) * 32) for side in (w, h)]
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < .5
                       else cv2.INTER_LINEAR)
    heat = (yield "det", normal(small))[0, 0]
    lines = []
    for quad in in_order(boxes(heat, w, h)):
        crop = cut(image, quad)
        flip = (yield "ori", normal(cv2.resize(crop, (160, 80))))[0]
        turned = bool(flip[1] > flip[0])
        text, score = yield from recognise(np.rot90(crop, 2) if turned else crop, characters)
        if text and score > .3:
            lines.append(OcrLine(text, score, upright(quad, turned)))
    again = join(image, lines)
    answer = None
    while True:
        try:
            crop = again.send(answer)
        except StopIteration as done:
            return done.value
        answer = yield from recognise(crop, characters)


def recognise(crop, characters):
    h, w = crop.shape[:2]
    wide = min(3200, int(np.ceil(48 * w / h)))
    small = cv2.resize(crop, (max(1, wide), 48)).astype(np.float32)[:, :, ::-1] / 127.5 - 1
    padded = np.zeros((1, 3, 48, max(320, wide)), np.float32)
    padded[0, :, :, :wide] = small.transpose(2, 0, 1)
    odds = (yield "rec", padded)[0]
    best, sure = odds.argmax(1), odds.max(1)
    keep = (best != 0) & np.r_[True, best[1:] != best[:-1]]     # CTC: 0 is blank
    text = "".join(characters[i - 1] for i in best[keep]).strip()
    return text, float(sure[keep].mean()) if keep.any() else 0.0


def boxes(heat, width, height):
    """Quads around the detected blobs, in page pixels (differentiable binarisation)."""
    contours, _ = cv2.findContours((heat > THRESHOLD).astype(np.uint8), cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    scale = np.array([width / heat.shape[1], height / heat.shape[0]])
    found = []
    for contour in contours[:1000]:
        centre, size, angle = cv2.minAreaRect(contour)
        if min(size) < 3:
            continue
        corners = cv2.boxPoints((centre, size, angle))
        x0, y0 = np.maximum(np.floor(corners.min(0)).astype(int), 0)
        x1, y1 = np.ceil(corners.max(0)).astype(int) + 1
        part = heat[y0:y1, x0:x1]
        mask = np.zeros(part.shape, np.uint8)
        cv2.fillPoly(mask, [(corners - (x0, y0)).astype(np.int32)], 1)
        if cv2.mean(part, mask)[0] < KEEP:
            continue
        # The model finds the middle of each line; grow it back to the full letters.
        grow = size[0] * size[1] * GROW / (2 * (size[0] + size[1]))
        quad = cv2.boxPoints((centre, (size[0] + 2 * grow, size[1] + 2 * grow), angle))
        quad = quad[np.argsort(quad[:, 0], kind="stable")]
        left, right = quad[:2], quad[2:]
        left, right = left[np.argsort(left[:, 1])], right[np.argsort(right[:, 1])]
        quad = np.array([left[0], right[0], right[1], left[1]]) * scale
        found.append(np.clip(np.round(quad), 0, (width, height)))
    return found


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
    return (MODELS / "characters.txt").read_text("utf-8").split("\n") + [" "]


class OnnxEngine:
    """Needs `pip install onnxruntime` and the files made by tools/convert_models.py."""
    name = "paddleocr-onnx"

    def __init__(self):
        self._lock, self._sessions = threading.Lock(), None

    def load(self):
        with self._lock:
            if self._sessions is None:
                import onnxruntime
                self._sessions = {name: onnxruntime.InferenceSession(
                    str(MODELS / f"{name}.onnx"), providers=["CPUExecutionProvider"])
                    for name in ("det", "ori", "rec")}
                self._characters = characters()
        return self._sessions

    def read(self, image):
        sessions = self.load()
        work, answer = steps(image, self._characters), None
        while True:
            try:
                name, value = work.send(answer)
            except StopIteration as done:
                return done.value
            answer = sessions[name].run(None, {"x": value})[0]
