"""Letters for PDFs that carry only the ones they used, and pair spacing from full fonts.

Most PDFs embed a cut-down font. Typing a letter that is not in it needs another copy of the same
typeface, or the closest one there is. That is never done without asking, and only the letters that
are missing are set in it, at the size, width and weight of the letters around them.
"""
import re
from functools import lru_cache
from io import BytesIO

import numpy as np
import pymupdf as pdf

from engine import index, open_pdf

from .catalog import CHAR_INDEX, catalog, load

ALIKE = {"arial": "Arimo", "helvetica": "Arimo", "liberationsans": "Arimo", "times": "Tinos",
         "liberationserif": "Tinos", "courier": "Cousine", "liberationmono": "Cousine",
         "calibri": "Carlito", "cambria": "Caladea", "georgia": "Gelasio"}
WEIGHTS = {"thin": 100, "hairline": 100, "extralight": 200, "ultralight": 200, "light": 300, "book": 400,
           "medium": 500, "semibold": 600, "demi": 600, "extrabold": 800, "ultrabold": 800,
           "bold": 700, "black": 900, "heavy": 900}
CLASSES = ("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "acemnorsuvwxz", "bdfhkl", "gpqy", "0123456789")
SIZE = 160                                     # Pixels per font size when shapes are compared
plain = lambda name: re.sub(r"[^a-z0-9]", "", name.lower())


class NeedsFont(ValueError):
    """The PDF's own font has no shape for some letters. `font` could be used instead."""

    def __init__(self, letters, font, same):
        shown = " ".join(letters)
        many = "letters" if len(letters) > 1 else "letter"
        name = f"{font.family} {font.style}"
        super().__init__(
            f"This PDF only carries the letters it used, and has no “{shown}”. " + (
                f"The missing {many} can be taken from the full {name} font." if same else
                f"The closest font that has the {many} is {name}. Only the missing {many} would be set in it."))
        self.extra = dict(letters=letters, font=dict(font.public(), same=same))


# Finding a font by the name a PDF gives it ------------------------------------------------------

def _style(name):
    """(weight, italic) that a font name states."""
    weight = next((w for k, w in WEIGHTS.items() if k in name), 400)
    return weight, any(k in name for k in ("italic", "oblique")) or name.endswith("it")


def named(name, fonts):
    """The font with a PDF's font name, or nothing. Name endings such as PSMT are ignored."""
    name = plain(name.split("+")[-1])
    families = {plain(f.family): f.family for f in fonts}
    own = max((k for k in families if name.startswith(k)), key=len, default=None)
    if own is None or not re.fullmatch(
            r"(ps|mt|std|pro|lt|regular|roman|normal|text|book|thin|hairline|extra|ultra|light|medium|semi|demi|bold"
            r"|black|heavy|italic|oblique|it|\d)*", name[len(own):]):
        return None
    weight, italic = _style(name[len(own):])
    found = min((f for f in fonts if f.family == families[own] and not (
        f.axes and f.style.split()[0] in ("Display", "Condensed"))),
        key=lambda f: (f.italic != italic, abs(f.weight - weight)), default=None)
    return found if found and found.italic == italic and abs(found.weight - weight) <= 100 else None


# Pair spacing ------------------------------------------------------------------------------------

def _pairs(face, axes=None):
    """Read a font's pair spacing. Returns f(left, right) in font sizes, or nothing."""
    chars, em, tables, simple = face.getBestCmap() or {}, face["head"].unitsPerEm, [], []
    shift = lambda device: 0
    if axes and "fvar" in face and "GDEF" in face and getattr(face["GDEF"].table, "VarStore", None):
        from fontTools.varLib.models import normalizeLocation
        from fontTools.varLib.varStore import VarStoreInstancer
        place = normalizeLocation(axes, {a.axisTag: (a.minValue, a.defaultValue, a.maxValue)
                                         for a in face["fvar"].axes})
        if "avar" in face:
            from fontTools.varLib.models import piecewiseLinearMap
            place = {k: piecewiseLinearMap(v, face["avar"].segments.get(k, {-1: -1, 0: 0, 1: 1})) for k, v in place.items()}
        store = VarStoreInstancer(face["GDEF"].table.VarStore, face["fvar"].axes, place)
        shift = lambda d: store[(d.StartSize << 16) + d.EndSize] if d and d.DeltaFormat == 0x8000 else 0
    if "GPOS" in face and face["GPOS"].table.FeatureList and face["GPOS"].table.LookupList:
        gpos = face["GPOS"].table
        scripts = {s.ScriptTag: s.Script for s in gpos.ScriptList.ScriptRecord} if gpos.ScriptList else {}
        script = scripts.get("latn") or scripts.get("DFLT")
        wanted = script.DefaultLangSys.FeatureIndex if script and script.DefaultLangSys else \
            range(len(gpos.FeatureList.FeatureRecord))
        lookups = sorted({i for k in wanted for i in gpos.FeatureList.FeatureRecord[k].Feature.LookupListIndex
                          if gpos.FeatureList.FeatureRecord[k].FeatureTag == "kern"})
        for i in lookups:
            subs = [getattr(t, "ExtSubTable", t) for t in gpos.LookupList.Lookup[i].SubTable]
            tables.append([t for t in subs if getattr(t, "LookupType", 0) == 2])
    elif "kern" in face:
        simple = [t for t in face["kern"].kernTables if hasattr(t, "kernTable")]
    if not any(tables) and not simple:
        return None
    advance = lambda v: ((getattr(v, "XAdvance", 0) or 0) + shift(getattr(v, "XAdvDevice", None))) if v else 0

    def one(table, a, b):
        if a not in table.Coverage.glyphs:
            return None
        if table.Format == 1:
            row = table.PairSet[table.Coverage.glyphs.index(a)].PairValueRecord
            return next((advance(r.Value1) for r in row if r.SecondGlyph == b), None)
        first = table.Class1Record[table.ClassDef1.classDefs.get(a, 0)]
        return advance(first.Class2Record[table.ClassDef2.classDefs.get(b, 0)].Value1)

    @lru_cache(None)
    def kern(left, right):
        a, b = chars.get(ord(left)), chars.get(ord(right))
        if not a or not b:
            return 0
        if simple:
            return sum(t.kernTable.get((a, b), 0) for t in simple) / em
        return sum(next((v for v in (one(t, a, b) for t in subs) if v is not None), 0) for subs in tables) / em
    return kern


@lru_cache(32)
def _kerns_of(font_id):
    from fontTools.ttLib import TTFont
    font = catalog.get(font_id)
    try:
        return _pairs(TTFont(font.path, fontNumber=font.index, lazy=True), font.axes)
    except Exception:                          # An odd table only means no help from it
        return None


def kerns(name, file):
    """Pair spacing for a PDF's font: from the embedded file, else from the full font of that name."""
    from fontTools.ttLib import TTFont
    if file and file[:4] in (b"\0\1\0\0", b"true", b"OTTO"):
        try:
            found = _pairs(TTFont(BytesIO(file), lazy=True))
            if found:
                return found
        except Exception:
            pass
    font = named(name, catalog.ensure().fonts)
    return _kerns_of(font.id) if font else None


# Choosing and fitting a stand-in ------------------------------------------------------------------

class Shapes:
    """How a PDF's own font draws the letters it has, as ink masks on a baseline."""

    def __init__(self, data, n, target):
        doc, page = open_pdf(data, n)
        page.set_rotation(0)
        model, spans = index(data, page)[:2]
        span = next(s for s in spans if s["id"] == target)
        region = span["region"]
        show = region.show
        self.name, self.faces, self.masks, self.wide = show.face.family, {}, {}, {}
        kin = {u.face: None for u in region.units if u.g and not u.face.name.startswith("GE")}
        for face in [f for f in model.faces.values() if f.family == self.name] + list(kin):
            for char, code in face.seen.items():
                if len(char) == 1 and char in CHAR_INDEX and char not in self.faces:
                    self.faces[char] = face, code
        sheet = pdf.open(stream=data, filetype="pdf")
        for char, (face, code) in sorted(self.faces.items())[:90]:
            self.masks[char] = _ink(sheet, face, code)
            self.wide[char] = face.width(code) / 1000
        self.masks = {c: m for c, m in self.masks.items() if m is not None}
        self.stretch = show.per / show.em if show.em else 1


def _ink(doc, face, code):
    page = doc.new_page(width=3 * SIZE, height=3 * SIZE)
    ref = doc.get_new_xref()
    doc.update_object(ref, "<<>>")
    doc.update_stream(ref, f"BT /F {SIZE} Tf {SIZE} {SIZE} Td <{code.hex()}> Tj ET".encode())
    doc.xref_set_key(page.xref, "Contents", f"{ref} 0 R")
    doc.xref_set_key(page.xref, "Resources", f"<</Font<</F {face.ref} 0 R>>>>")
    pix = doc.reload_page(page).get_pixmap(colorspace=pdf.csGRAY)
    ink = 255 - np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    doc.delete_page(-1)
    return _measured(ink, SIZE, 2 * SIZE)


def _measured(ink, x, base):
    """(mask, left, right, top, bottom, area, edge) in font sizes, with y up from the baseline."""
    rows, cols = np.flatnonzero(ink.max(1) > 127), np.flatnonzero(ink.max(0) > 127)
    if not len(rows):
        return None
    part = ink[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1].astype(np.float32) / 255
    padded = np.pad(part, 1)
    edge = np.hypot(padded[1:, 1:] - padded[:-1, 1:], padded[1:, 1:] - padded[1:, :-1]).sum()
    return (part, (cols[0] - x) / SIZE, (cols[-1] + 1 - x) / SIZE, (base - rows[0]) / SIZE,
            (base - rows[-1] - 1) / SIZE, part.sum() / SIZE**2, edge / SIZE)


def _of(font, char):
    """The same measurements for a font of the collection."""
    from PIL import Image, ImageDraw
    image = Image.new("L", (3 * SIZE, 3 * SIZE))
    ImageDraw.Draw(image).text((SIZE, 2 * SIZE), char, font=load(font, SIZE), fill=255, anchor="ls")
    return _measured(np.asarray(image), SIZE, 2 * SIZE)


def _near(chars, letters):
    """The known letters that tell most about the missing ones."""
    kinds = {k for k in CLASSES if any(c in k for c in letters)}
    same = [c for c in chars if any(c in k for k in kinds)]
    return same if len(same) > 1 else [c for c in chars if c.isalnum()] or list(chars)


def _loss(shapes, font, chars):
    """How far a font is from the shapes of the PDF's letters, at its best size."""
    import cv2
    pairs = [(shapes.masks[c], _of(font, c)) for c in chars]
    pairs = [(a, b) for a, b in pairs if b]
    if not pairs:
        return 9
    size = np.median([(a[3] - a[4]) / max(.05, b[3] - b[4]) for a, b in pairs])
    total = 0
    for a, b in pairs:
        h, w = a[0].shape
        fitted = cv2.resize(b[0], (max(1, round(b[0].shape[1] * size)), max(1, round(b[0].shape[0] * size))))
        H, W = max(h, fitted.shape[0]), max(w, fitted.shape[1])
        x, y = np.zeros((H, W)), np.zeros((H, W))
        x[H-h:, (W-w)//2:(W-w)//2+w] = a[0]
        y[H-fitted.shape[0]:, (W-fitted.shape[1])//2:(W-fitted.shape[1])//2+fitted.shape[1]] = fitted
        total += np.abs(x - y).sum() / (x.sum() + y.sum()) + abs(a[4] - b[4] * size)
    return total / len(pairs)


def suggest(data, n, target, letters):
    """Returns (font, whether it is the same typeface, its size, width and stroke for this text)."""
    fonts = catalog.ensure().fonts
    able = [f for f in fonts if _draws(f, letters) and not (
        f.axes and f.style.split()[0] in ("Display", "Condensed"))]
    bundled = [f for f in able if f.source == "bundled"]
    if not bundled:
        raise ValueError("No available font has all of these letters.")
    shapes = Shapes(data, n, target)
    known = [c for c in shapes.masks if c in CHAR_INDEX]
    for some in (bundled, able):
        font = named(shapes.name, some)
        if font and (font.source == "bundled" or _allowed(font)) and (
                len(known) < 3 or _loss(shapes, font, known[:24]) < .16):
            return font, True, (1, 1, 0)
    weight, italic = _style(plain(shapes.name))
    if len(known) < 3:                         # Too little to compare: go by the name
        family = next((v for k, v in ALIKE.items() if plain(shapes.name).startswith(k)), "Arimo")
        return min((f for f in bundled if f.family == family),
                   key=lambda f: (f.italic != italic, abs(f.weight - weight))), False, (1, 1, 0)
    # The letters' measurements rule out most fonts. The rest are compared by shape.
    rows = np.array([CHAR_INDEX[c] for c in known])
    own = np.array([[shapes.masks[c][1], shapes.masks[c][2], shapes.masks[c][3], shapes.masks[c][4],
                     shapes.masks[c][5] ** .5] for c in known])
    table = np.stack([catalog.metrics[catalog.row[f.id]][rows][:, 1:6] for f in bundled]).astype(float)
    table[..., 4] = np.sqrt(np.maximum(0, table[..., 4]))
    size = np.nanmedian((own[None, :, 2] - own[None, :, 3]) / np.maximum(.05, table[..., 2] - table[..., 3]), 1)
    far = np.nanmean(np.abs(table * size[:, None, None] - own).sum(2), 1)
    far += [.05 * (f.italic != italic) for f in bundled]
    order = np.argsort(np.where(np.isnan(far), 9, far), kind="stable")[:14]
    chars = (_near(known, letters) + known)[:16]
    chars = list(dict.fromkeys(chars))
    # A font drawn after the PDF's own typeface has the right forms of letters like g, Q and J.
    twin = next((v for k, v in ALIKE.items() if plain(shapes.name).startswith(k)), None)
    some = [bundled[i] for i in order]
    some += [f for f in bundled if f.family == twin and f.italic == italic and f not in some]
    some += [f for f in bundled if f not in some and f.italic == italic and
             f.family in {o.family for o in some[:6]} and abs(f.weight - weight) <= 200]

    def cost(f):
        # An outline can make letters heavier, though less well, but never lighter.
        lack = _lack(shapes, f, letters)[2]
        return _loss(shapes, f, chars) * (.7 if f.family == twin else 1) + (2 * lack if lack > 0 else -4 * lack)
    font = min(some, key=cost)
    return font, False, fit(shapes, font, letters)


def fit(shapes, font, letters):
    """Size, width and extra stroke that make a font's letters match the ones around them."""
    size, width, lack = _lack(shapes, font, letters)
    stroke = min(lack, .05)
    return round(size, 3), round(width, 3), round(stroke, 4) if stroke > .004 else 0


def _lack(shapes, font, letters):
    """Size and width to match the letters around, and how much thicker (below 0: thinner) to be then."""
    chars = _near(shapes.masks, letters)
    pairs = [(shapes.masks[c], _of(font, c)) for c in chars]
    pairs = [(a, b) for a, b in pairs if b]
    if not pairs:
        return 1, 1, 0
    size = float(np.clip(np.median([(a[3] - a[4]) / (b[3] - b[4]) for a, b in pairs]), .7, 1.4))
    width = float(np.clip(np.median([(a[2] - a[1]) / ((b[2] - b[1]) * size) for a, b in pairs]), .85, 1.18))
    # An outline of width t adds half of it outside the shape, all along its edge.
    lack = np.median([(a[5] - b[5] * size**2 * width) / max(.1, b[6] * size * (1 + width) / 2) for a, b in pairs])
    return size, width, float(2 * lack)


def _draws(font, text):
    table = catalog.metrics[catalog.row[font.id]]
    return all(c == " " or c in CHAR_INDEX and not np.isnan(table[CHAR_INDEX[c], 1]) for c in text)


@lru_cache(64)
def _may_embed(path, index):
    from fontTools.ttLib import TTFont
    try:
        return TTFont(path, fontNumber=index, lazy=True)["OS/2"].fsType & 0xf not in (2, 3)
    except Exception:
        return False


def _allowed(font):
    """Whether an installed font's licence flags let it be put into a document."""
    return _may_embed(font.path, font.index)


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
