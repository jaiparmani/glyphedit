"""Choose engines by name. Set GLYPHEDIT_OCR, _FONTS, _INPAINT, _RENDER or _REGIONS to switch."""
import os
import threading
from functools import lru_cache
from importlib import import_module

ENGINES = {
    "ocr": {"paddleocr": "ocr.engines.paddle:PaddleEngine",
            "onnx": "ocr.engines.onnx:OnnxEngine"},
    "fonts": {"synthesis": "ocr.engines.fontmatch:SynthesisMatcher"},
    "inpaint": {"texture": "ocr.engines.inpaint:TextureInpainter",
                "telea": "ocr.engines.inpaint:TeleaInpainter"},
    "render": {"pillow": "ocr.engines.render:PillowRenderer"},
    "regions": {"contrast": "objects.regions:ContrastRegions"},
}
DEFAULTS = {"ocr": "paddleocr", "fonts": "synthesis", "inpaint": "texture", "render": "pillow",
            "regions": "contrast"}
_overrides = {}
# Reading a page takes a lot of memory, so pages wait for each other.
_reading = threading.BoundedSemaphore(1 if os.environ.get("GLYPHEDIT_HOSTED") == "1" else 2)
WAIT = 120                                     # Seconds to queue before giving up


class Unavailable(RuntimeError):
    """A part of the app can not work right now. Trying again later may help."""


def chosen(kind):
    return os.environ.get("GLYPHEDIT_" + kind.upper(), DEFAULTS[kind])


@lru_cache(None)
def _load(kind, name):
    if name not in ENGINES[kind]:
        raise ValueError(f"Unknown {kind} engine {name!r}. Choose from {sorted(ENGINES[kind])}.")
    module, cls = ENGINES[kind][name].split(":")
    return getattr(import_module(module), cls)()


def get(kind):
    return _overrides.get(kind) or _load(kind, chosen(kind))


def override(kind, engine):
    """Use a ready-made engine, for tests or plug-ins. None restores the default."""
    _overrides[kind] = engine


def read(image):
    """Recognise the text of a page, saying clearly why when that is impossible."""
    try:
        engine = get("ocr")
    except (ImportError, OSError) as exc:
        raise Unavailable("Text recognition is not installed correctly. Run sh run.sh again.") from exc
    if not _reading.acquire(timeout=WAIT):
        raise Unavailable("Other pages are still being read. Try again in a minute.")
    try:
        return engine.read(image)
    except MemoryError as exc:
        raise Unavailable("This page needs more memory than is free. Try a smaller scan.") from exc
    except (ImportError, OSError, RuntimeError) as exc:
        raise Unavailable("Text recognition stopped. Try again; your edits are safe.") from exc
    finally:
        _reading.release()


def names():
    return {kind: getattr(_overrides.get(kind), "name", chosen(kind)) for kind in ENGINES}
