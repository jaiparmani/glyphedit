"""Choose engines by name. Set GLYPHEDIT_OCR, _FONTS, _INPAINT, _RENDER or _REGIONS to switch."""
import os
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


def names():
    return {kind: getattr(_overrides.get(kind), "name", chosen(kind)) for kind in ENGINES}
