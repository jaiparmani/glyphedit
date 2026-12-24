"""Contracts between the image path and its replaceable engines."""
from dataclasses import dataclass
from typing import Protocol

import numpy as np

# Images are RGB uint8 arrays (height, width, 3). Quads are float arrays (4, 2) in
# reading order: top-left, top-right, bottom-right, bottom-left.


@dataclass
class OcrLine:
    text: str
    confidence: float
    quad: np.ndarray


@dataclass
class Font:
    id: str
    path: str
    index: int
    family: str
    style: str
    weight: int
    italic: bool
    source: str                     # "system" or "bundled"
    axes: dict | None = None        # Variation settings, for variable fonts

    def public(self):
        return dict(id=self.id, family=self.family, style=self.style, weight=self.weight,
                    italic=self.italic, source=self.source)


@dataclass
class Style:
    font_id: str
    size: float
    color: str = "#111111"
    letter_spacing: float = 0.0
    line_height: float = 0.0
    baseline: float = 0.0
    align: str = "left"
    stretch: float = 1.0
    wrap: bool = False
    fit: str = "none"
    texture: bool = True
    reuse: bool = True


@dataclass
class Match:
    font: Font
    score: float
    size: float
    letter_spacing: float
    stretch: float
    baseline: float


@dataclass
class Placed:
    """A word positioned in a quad's rectified space. `x` is the pen origin."""
    text: str
    x: float
    baseline: float


@dataclass
class Finish:
    """Print and scan texture to reproduce on new glyphs, in page pixels."""
    blur: float = 0.0               # Gaussian sigma
    grain: float = 0.0              # Standard deviation of brightness inside ink
    gain: float = 1.0               # Ink spread: above 1 prints heavier


class OcrEngine(Protocol):
    name: str

    def read(self, image: np.ndarray) -> list[OcrLine]: ...


class FontMatcher(Protocol):
    name: str

    def rank(self, samples: list, fonts: list[Font], top: int) -> list[Match]:
        """Rank fonts against `samples`: typography.Line measurements in one style."""


class Inpainter(Protocol):
    name: str

    def fill(self, image: np.ndarray, mask: np.ndarray, avoid: np.ndarray) -> np.ndarray:
        """Replace masked pixels. Never copy texture from pixels set in `avoid`."""


class TextRenderer(Protocol):
    name: str

    def advance(self, text: str, style: Style, font: Font) -> float:
        """Width of a word, including letter spacing and stretch."""

    def draw(self, words: list[Placed], quad: np.ndarray, style: Style, font: Font,
             finish: Finish, shape: tuple, sag: float) -> tuple[np.ndarray, int, int] | None:
        """Ink coverage (0..1) in page pixels and the page position of its corner."""
