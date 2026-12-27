"""Small PDFs typeset by hand, so that an edited page can be compared with one set afresh."""
from functools import lru_cache
from io import BytesIO

import pymupdf as pdf
from fontTools import subset
from fontTools.ttLib import TTFont

from ocr.catalog import BUNDLED
from ocr.standin import _pairs

SERIF = "crimsontext/CrimsonText-Regular.ttf"
BOLD = "crimsontext/CrimsonText-Bold.ttf"
SANS = "lato/Lato-Regular.ttf"


@lru_cache(None)
def _whole(path):
    face = TTFont(BUNDLED / path)
    return face, face.getBestCmap(), face["hmtx"].metrics, _pairs(face)


class Font:
    """A font cut down to some letters, embedded as `kind` "wide" (Identity-H) or "simple" (WinAnsi)."""

    def __init__(self, sheet, name, path, letters, kind="wide", ligatures=()):
        self.name, self.kind, self.path = name, kind, path
        self.face, self.chars, self.widths, self.pairs = _whole(path)
        self.em = self.face["head"].unitsPerEm
        self.ligatures = {t: g for t, g in ligatures if g in self.widths}
        cut = TTFont(BUNDLED / path, recalcTimestamp=False)
        options = subset.Options(layout_features=[], retain_gids=True, notdef_outline=True, hinting=False)
        maker = subset.Subsetter(options)
        maker.populate(unicodes={32, *map(ord, letters)}, glyphs=list(self.ligatures.values()))
        maker.subset(cut)
        out = BytesIO()
        cut.save(out)
        doc, base = sheet.doc, "ABCDEF+" + self.face["name"].getDebugName(6)
        file = sheet.object("<<>>", out.getvalue())
        about = sheet.object(f"<</Type/FontDescriptor/FontName/{base}/Flags 32/FontBBox[-200 -300 1200 1000]"
                             f"/ItalicAngle 0/Ascent 900/Descent -250/CapHeight 650/StemV 80/FontFile2 {file} 0 R>>")
        if kind == "simple":
            row = [self.width(chr(c)) if chr(c) in letters + " " else 0 for c in range(32, 127)]
            self.ref = sheet.object(f"<</Type/Font/Subtype/TrueType/BaseFont/{base}/Encoding/WinAnsiEncoding/FirstChar 32"
                                    f"/LastChar 126/Widths[{' '.join(f'{w:.2f}' for w in row)}]/FontDescriptor {about} 0 R>>")
            return
        used = {c: self.face.getGlyphID(self.chars[ord(c)]) for c in {" ", *letters}}
        used |= {t: self.face.getGlyphID(g) for t, g in self.ligatures.items()}
        wide = " ".join(f"{g}[{self.width(t):.2f}]" for t, g in used.items())
        rows = "\n".join(f"<{g:04X}><{t.encode('utf-16-be').hex()}>" for t, g in used.items())
        texts = sheet.object("<<>>", f"/CIDInit /ProcSet findresource begin 12 dict begin begincmap 1 begincodespacerange "
                             f"<0000><FFFF> endcodespacerange {len(used)} beginbfchar\n{rows}\nendbfchar endcmap".encode())
        inner = sheet.object(f"<</Type/Font/Subtype/CIDFontType2/BaseFont/{base}/CIDToGIDMap/Identity/DW 0/W[{wide}]"
                             f"/CIDSystemInfo<</Registry(Adobe)/Ordering(Identity)/Supplement 0>>/FontDescriptor {about} 0 R>>")
        self.ref = sheet.object(f"<</Type/Font/Subtype/Type0/BaseFont/{base}/Encoding/Identity-H"
                                f"/DescendantFonts[{inner} 0 R]/ToUnicode {texts} 0 R>>")

    def width(self, text):
        name = self.ligatures.get(text) or self.chars[ord(text)]
        return self.widths[name][0] / self.em * 1000

    def split(self, text):
        out = []
        while text:
            out.append(next((t for t in sorted(self.ligatures, key=len, reverse=True) if text.startswith(t)), text[0]))
            text = text[len(out[-1]):]
        return out

    def code(self, text):
        if self.kind == "simple":
            return f"{ord(text):02X}"
        return f"{self.face.getGlyphID(self.ligatures.get(text) or self.chars[ord(text)]):04X}"

    def kern(self, a, b):
        return self.pairs(a[-1], b[0]) * 1000 if " " not in a + b else 0

    def length(self, text, size):
        parts = self.split(text)
        return (sum(map(self.width, parts)) + sum(self.kern(a, b) for a, b in zip(parts, parts[1:]))) * size / 1000

    def tj(self, text, space=0):
        """The array that draws a text, with pair spacing and `space` thousandths more per space."""
        parts, out = self.split(text), "["
        for a, b in zip(parts, [*parts[1:], None]):
            out += f"<{self.code(a)}>"
            move = (self.kern(a, b) if b else 0) + (space if a == " " else 0)
            out += f"{-move:.3f}" if abs(move) > 1e-6 else ""
        return out + "] TJ"


class Sheet:
    """A file made of raw instructions."""

    def __init__(self, width=420, height=300):
        self.doc, self.size = pdf.open(), (width, height)

    def object(self, text, stream=None):
        ref = self.doc.get_new_xref()
        self.doc.update_object(ref, text)
        if stream is not None:
            self.doc.update_stream(ref, stream, new=True)
        return ref

    def page(self, body, fonts, more="", rotation=0):
        page = self.doc.new_page(width=self.size[0], height=self.size[1])
        self.doc.xref_set_key(page.xref, "Contents", f"{self.object('<<>>', body.encode())} 0 R")
        self.doc.xref_set_key(page.xref, "Resources", self.resources(fonts, more))
        page.set_rotation(rotation)
        return page

    @staticmethod
    def resources(fonts, more=""):
        return "<</Font<<" + "".join(f"/{f.name} {f.ref} 0 R" for f in fonts) + f">>{more}>>"

    def form(self, body, fonts, box, more=""):
        return self.object(f"<</Type/XObject/Subtype/Form/BBox[{box}]/Resources{self.resources(fonts, more)}>>", body.encode())

    def bytes(self):
        return self.doc.tobytes(garbage=1)
