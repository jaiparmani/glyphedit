"""PaddleOCR text detection and recognition, running locally."""
import os
import threading

import numpy as np

from ..interfaces import OcrLine
from .lines import join, upright

# Use cached models without asking a model host whether it is reachable.
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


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
                    lang=os.environ.get("GLYPHEDIT_LANG", "en"), use_doc_orientation_classify=False,
                    use_doc_unwarping=False, use_textline_orientation=True)
        return self._model

    def read(self, image):
        steps = join(image, self._pass(image))
        answer = None
        while True:
            try:
                answer = self._recognise(steps.send(answer))
            except StopIteration as done:
                return done.value

    def _pass(self, image):
        model = self.load()
        with self._lock:                       # The predictor is not thread-safe
            result = model.predict(np.ascontiguousarray(image[:, :, ::-1]))[0]
        lines = []
        for text, score, quad, turned in zip(result["rec_texts"], result["rec_scores"],
                                             result["rec_polys"],
                                             result["textline_orientation_angles"]):
            if text.strip() and score > .3:
                lines.append(OcrLine(text.strip(), float(score), upright(quad, turned == 1)))
        return lines

    def _recognise(self, crop):
        with self._lock:
            if self._reader is None:
                from paddleocr import TextRecognition
                self._reader = TextRecognition(model_name="PP-OCRv6_medium_rec")
            result = self._reader.predict(np.ascontiguousarray(crop[:, :, ::-1]))[0]
        return result["rec_text"].strip(), float(result["rec_score"])
