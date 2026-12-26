"""A full font for PDFs that carry only the letters they used.

Most PDFs embed a cut-down font. Typing a letter that is not in it needs another copy of the same
typeface, or the closest one there is. That is never done without asking.
"""
import re
from io import BytesIO

import numpy as np
import pymupdf as pdf

from . import paint, registry
from . import typography as typo
from .catalog import CHAR_INDEX, catalog

ALIKE = {"arial": "Arimo", "helvetica": "Arimo", "liberationsans": "Arimo", "times": "Tinos",
         "liberationserif": "Tinos", "courier": "Cousine", "liberationmono": "Cousine",
         "calibri": "Carlito", "cambria": "Caladea", "georgia": "Gelasio"}
plain = lambda name: re.sub(r"[^a-z0-9]", "", name.lower())


class NeedsFont(ValueError):
    """The PDF's own font has no shape for some letters. `font` could be used instead."""

    def __init__(self, letters, font, same):
        shown = " ".join(letters)
        many = "letters" if len(letters) > 1 else "letter"
        name = f"{font.family} {font.style}"
        super().__init__(
            f"This PDF only carries the letters it used, and has no “{shown}”. " + (
                f"The full {name} font can be used for this line instead." if same else
                f"The closest font that has the {many} is {name}. The line would be set in it."))
        self.extra = dict(letters=letters, font=dict(font.public(), same=same))


def suggest(data, n, span, text):
    """Returns (font, whether it is the same typeface)."""
    able = [f for f in catalog.ensure().fonts if f.source == "bundled" and not (
        f.axes and f.style.split()[0] in ("Display", "Condensed")) and _draws(f, text)]
    if not able:
        raise ValueError("No available font has all of these letters.")
    name = plain(span["font"].split("+")[-1])
    bold = any(w in name for w in ("bold", "black", "heavy"))
    weight = 600 if "semibold" in name or "demi" in name else 500 if "medium" in name else \
        700 if bold else 400
    italic = "italic" in name or "oblique" in name
    families = {plain(f.family): f.family for f in able}
    own = max((k for k in families if name.startswith(k)), key=len, default=None)
    other = next((v for k, v in ALIKE.items() if name.startswith(k)), None)
    family = families[own] if own else other
    if family and any(f.family == family for f in able):
        return min((f for f in able if f.family == family),
                   key=lambda f: (f.italic != italic, abs(f.weight - weight))), bool(own)
    page = pdf.open(stream=data, filetype="pdf")[n]
    page.set_rotation(0)
    box = pdf.Rect(span["box"])
    scale = min(8, max(2, 60 / max(1, box.height)))
    around = (box + (-4, -4, 4, 4)) & page.rect
    pix = page.get_pixmap(matrix=pdf.Matrix(scale, scale), clip=around, alpha=False)
    image = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    x0, y0, x1, y1 = (box - (around.x0, around.y0, around.x0, around.y0)) * scale
    line = typo.measure(image, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float), span["text"])
    found = registry.get("fonts").read(line, able) if line.words else None
    if not found:
        return next(f for f in able if f.family == "Arimo"), False
    return paint.identify([found])[0].font, False


def _draws(font, text):
    table = catalog.metrics[catalog.row[font.id]]
    return all(c == " " or c in CHAR_INDEX and not np.isnan(table[CHAR_INDEX[c], 1]) for c in text)


def cut(font, text):
    """The font with only the letters of `text`, ready to embed."""
    from fontTools import subset
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    face = TTFont(font.path, fontNumber=font.index, recalcTimestamp=False)
    cutter = subset.Subsetter(subset.Options(layout_features=[], notdef_outline=True, hinting=False))
    cutter.populate(unicodes={32, *map(ord, text)})
    cutter.subset(face)
    if font.axes:
        face = instantiateVariableFont(face, dict(font.axes))
        for record in face["name"].names:      # A variable file is named after its default weight
            if record.nameID == 6:
                record.string = f"{font.family}-{font.style}".replace(" ", "")
    out = BytesIO()
    face.save(out)
    return out.getvalue()
