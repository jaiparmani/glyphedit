"""PaddleOCR text detection and recognition, running locally."""
import os
import threading

import cv2
import numpy as np

from .. import geometry as geo
from ..interfaces import OcrLine

# Use cached models without asking a model host whether it is reachable.
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def _hosted():
    return os.environ.get("GLYPHEDIT_HOSTED") == "1"


def _inference_options():
    # PaddlePaddle 3.3.x oneDNN crashes on PIR array attributes on x86 CPU.
    # Keep the original desktop settings; use the portable CPU path in cloud.
    if _hosted():
        return {"device": "cpu", "enable_mkldnn": False, "cpu_threads": 1}
    return {}


def _pipeline_options():
    if _hosted():
        # Reduce model and working-set size for the 1 GB trial container.
        return {
            "text_detection_model_name": "PP-OCRv6_small_det",
            "text_recognition_model_name": "PP-OCRv6_small_rec",
            "text_det_limit_side_len": 1600,
            "text_det_limit_type": "max",
        }
    return {"lang": os.environ.get("GLYPHEDIT_LANG", "en")}


def _ocr_input(image):
    """Reduce the inference image only, returning the original coordinate scale."""
    h, w = image.shape[:2]
    if not _hosted() or max(h, w) <= 1600:
        return image, (1., 1.)
    scale = 1600 / max(h, w)
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    return cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA), (w/sw, h/sh)


class PaddleEngine:
    name = "paddleocr"

    def __init__(self):
        self._lock = threading.Lock()
        self._model = self._reader = None

    def load(self):
        with self._lock:
            if self._model is None:
                from paddleocr import PaddleOCR
                self._model = PaddleOCR(
                    use_doc_orientation_classify=False, use_doc_unwarping=False,
                    use_textline_orientation=True, **_pipeline_options(), **_inference_options())
        return self._model

    def read(self, image):
        lines = self._pass(image)
        # The overlap re-reader loads a second recognizer; keep one model in the cloud.
        return lines if _hosted() else self._join(image, lines)

    def _pass(self, image):
        model = self.load()
        image, scale = _ocr_input(image)
        with self._lock:                       # The predictor is not thread-safe
            result = model.predict(np.ascontiguousarray(image[:, :, ::-1]))[0]
        lines = []
        for text, score, quad, turned in zip(result["rec_texts"], result["rec_scores"],
                                             result["rec_polys"],
                                             result["textline_orientation_angles"]):
            quad = np.asarray(quad, float) * np.asarray(scale)
            width = np.hypot(*(quad[1] - quad[0]))
            height = np.hypot(*(quad[3] - quad[0]))
            if height >= 1.5 * width:          # PaddleOCR turns tall crops anticlockwise
                quad = np.roll(quad, -1, 0)
            if turned == 1:
                quad = np.roll(quad, -2, 0)
            if text.strip() and score > .3:
                lines.append(OcrLine(text.strip(), float(score), quad))
        return lines

    def _join(self, image, lines):
        """Reunite one line that was detected as overlapping pieces, by reading it again."""
        i = 0
        while i < len(lines):
            for j in range(i + 1, len(lines)):
                quad = self._shared(lines[i], lines[j])
                if quad is None:
                    continue
                text, score = self._recognise(geo.rectify(image, quad))
                longest = max(len(lines[i].text), len(lines[j].text))
                if score > .8 and len(text) >= longest:
                    lines[i] = OcrLine(text, score, quad)
                    del lines[j]
                    i = -1
                    break
            i += 1
        return lines

    @staticmethod
    def _shared(a, b):
        """The quad around two pieces of one line, or None if they are separate."""
        if abs((geo.angle(a.quad) - geo.angle(b.quad) + 180) % 360 - 180) > 6:
            return None
        ha, hb = geo.size(a.quad)[1], geo.size(b.quad)[1]
        if max(ha, hb) > 1.7 * min(ha, hb):
            return None
        turn = np.radians((geo.angle(a.quad) + geo.angle(b.quad)) / 2)
        u = np.array([np.cos(turn), np.sin(turn)])
        v = np.array([-u[1], u[0]])
        if abs((a.quad.mean(0) - b.quad.mean(0)) @ v) > .35 * min(ha, hb):
            return None
        xa, xb = a.quad @ u, b.quad @ u
        if min(xa.max(), xb.max()) - max(xa.min(), xb.min()) <= 0:
            return None
        return geo.bound(np.concatenate([a.quad, b.quad]), u)

    def _recognise(self, crop):
        with self._lock:
            if self._reader is None:
                from paddleocr import TextRecognition
                self._reader = TextRecognition(model_name="PP-OCRv6_medium_rec", **_inference_options())
            result = self._reader.predict(np.ascontiguousarray(crop[:, :, ::-1]))[0]
        return result["rec_text"].strip(), float(result["rec_score"])
