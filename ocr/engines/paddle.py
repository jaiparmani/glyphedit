"""PaddleOCR text detection and recognition, running locally."""
import os
import threading

import cv2
import numpy as np

from ..interfaces import OcrLine
from ..shaping import shaped
from . import hindi
from .lines import settle, upright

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
        self._model = self._reader = self._hindi = None

    def load(self):
        with self._lock:
            if self._model is None:
                from paddleocr import PaddleOCR
                self._model = PaddleOCR(
                    use_doc_orientation_classify=False, use_doc_unwarping=False,
                    use_textline_orientation=True, **_pipeline_options(), **_inference_options())
                if not _hosted():
                    from .onnx import HindiReader
                    self._hindi = HindiReader()
        return self._model

    def read(self, image):
        lines = self._pass(image)
        # The overlap re-reader loads a second recognizer; keep one model in the cloud.
        if _hosted():
            return [v for v in lines if v.text and v.confidence > .3]
        if self._hindi:
            lines = self._chosen(hindi.pick(image, lines))
            if any(shaped(v.text) for v in lines):     # Look again for faint Hindi lines
                inside = lambda v: any(cv2.pointPolygonTest(w.quad.astype(np.float32), tuple(map(float, p)), False) >= 0
                                       for w in lines for p in (v.quad.mean(0), v.quad[:2].mean(0)))
                more = [v for v in self._pass(image, text_det_box_thresh=hindi.WEAK) if not inside(v)]
                lines += self._chosen(hindi.only(image, more))
                lines.sort(key=lambda v: v.quad[:, 1].min())
        steps = settle(image, lines)
        answer = None
        while True:
            try:
                answer = self._recognise(steps.send(answer))
            except StopIteration as done:
                return done.value

    def _chosen(self, work):
        answer = None
        while True:
            try:
                name, crop = work.send(answer)
            except StopIteration as done:
                return done.value
            answer = self._hindi(crop) if name == "hindi" else (*self._recognise(crop), None)

    def _pass(self, image, **options):
        model = self.load()
        image, scale = _ocr_input(image)
        with self._lock:                       # The predictor is not thread-safe
            result = model.predict(np.ascontiguousarray(image[:, :, ::-1]), **options)[0]
        lines = []
        # On a page without text the pipeline stops early and leaves some of these out.
        texts = result.get("rec_texts") or []
        angles = result.get("textline_orientation_angles")
        if angles is None or len(angles) != len(texts):
            angles = [0] * len(texts)
        if not len(texts):
            return lines
        for text, score, quad, turned in zip(texts, result["rec_scores"], result["rec_polys"],
                                             angles):
            quad = np.asarray(quad, float) * np.asarray(scale)
            lines.append(OcrLine(text.strip(), float(score), upright(quad, turned == 1)))
        return lines

    def _recognise(self, crop):
        with self._lock:
            if self._reader is None:
                from paddleocr import TextRecognition
                self._reader = TextRecognition(model_name="PP-OCRv6_medium_rec", **_inference_options())
            result = self._reader.predict(np.ascontiguousarray(crop[:, :, ::-1]))[0]
        return result["rec_text"].strip(), float(result["rec_score"])
