"""Conservative content-stream edits. Never draw over an existing string.

A page is read the way a viewer reads it: every drawn glyph gets a position, and glyphs become
lines whatever way the file cuts them up. An edit sets new glyph positions for a line, and only
the instructions that draw that line are written again.
"""
from bisect import bisect
from hashlib import sha1
from io import BytesIO
from math import ceil, floor

import pymupdf as pdf
from PIL import Image, ImageChops, ImageDraw
from pypdf import PdfReader
from pypdf._codecs import adobe_glyphs, charset_encoding
from pypdf.generic import (ArrayObject, ByteStringObject, ContentStream, DictionaryObject, FloatObject,
                           NameObject, NullObject)


LABEL = "Edited with GlyphEdit: text in this image was replaced."
COPY_LABEL = "Editable copy made from an image with GlyphEdit. Not the original document."
GAP = .16                                      # Wider gaps read as spaces (all in font sizes)
WIDE = .6                                      # Wider gaps separate columns
KERNED = 0.012                                 # Smaller pair spacing is rounding
MAX_PAGE = 14400  # Largest page side in points that PDF viewers commonly support.
LIGATURES = dict(zip("\ufb00\ufb01\ufb02\ufb03\ufb04\ufb05\ufb06", ("ff", "fi", "fl", "ffi", "ffl", "st", "st")))
ALIKE = {"'": "\u2019", "\u2019": "'", '"': "\u201d", "-": "\u2010\u2011\xad", " ": "\xa0", "\u2212": "-"}
STANDARD = {"arial": "helv", "helvetica": "helv", "times": "tiro", "courier": "cour"}
# Letters whose sides look alike get the same pair spacing.
LEFT = ("ceo\u00e9\u00e8\u00f6\u00f3d q", "bop\u00f6\u00f3", "mnhu", "vwy", "VW", "AÄÀÁ", "OQDÖ", ".,", "TŤ", "-\u2010\u2013")
RIGHT = ("aceodgqs\u00e9\u00e8\u00f6\u00f3\u00e4\u00e1", "mnrpiu", "vwy", "VW", "AÄÀÁ", "OCGQÖ", ".,", "-\u2010\u2013", "bhkl")
COLOURS = {b"g": b"G", b"rg": b"RG", b"k": b"K", b"cs": b"CS", b"sc": b"SC", b"scn": b"SCN"}


class MissingLetters(ValueError):
    """The PDF's font has no known shape for some letters."""

    def __init__(self, letters):
        super().__init__("No verified font codes for " + repr("".join(letters)))
        self.letters = letters


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def open_pdf(data, number):
    require(data[:1024].lstrip().startswith(b"%PDF-"), "Choose a PDF file.")
    doc = pdf.open(stream=data, filetype="pdf")
    require(not doc.needs_pass and not doc.metadata.get("encryption"),
            "Encrypted documents are unsupported.")
    require(0 <= number < len(doc), "Page unavailable.")
    page = doc[number]
    require(0 < page.rect.width <= MAX_PAGE and 0 < page.rect.height <= MAX_PAGE,
            "Page size outside the preview limit.")
    return doc, page


def scan(page):
    """Visible glyphs by paint sequence. Letters that share one glyph count once, as does text that
    is filled and then outlined."""
    found, filled, last = [], [], None
    for s in page.get_texttrace():
        if s["type"] == 0:
            filled = filled + [s["chars"]] if last == 0 else [s["chars"]]
        last = s["type"]
        if last == 1 and s["chars"] in filled:
            filled = filled[filled.index(s["chars"]) + 1:]
            continue
        found += [c + (s["font"], s["size"], s["color"], s["type"], s["dir"], s["opacity"])
                  for c in s["chars"] if c[1] >= 0]
    return found


def mul(a, b):
    """The matrix that applies `a`, then `b`."""
    return (a[0]*b[0] + a[1]*b[2], a[0]*b[1] + a[1]*b[3], a[2]*b[0] + a[3]*b[2], a[2]*b[1] + a[3]*b[3],
            a[4]*b[0] + a[5]*b[2] + b[4], a[4]*b[1] + a[5]*b[3] + b[5])


def at(m, x, y):
    return x*m[0] + y*m[2] + m[4], x*m[1] + y*m[3] + m[5]


def plain(value):
    return value.get_object() if hasattr(value, "get_object") else value


def entry(table, key):
    found = plain(table.get(key)) if table else None
    return None if isinstance(found, NullObject) else found


def median(values):
    return sorted(values)[len(values) // 2]


def hull(points):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


# Fonts ------------------------------------------------------------------------------------------

def cmap(stream):
    """Read a character map: {code: text}, code lengths and whether it is a plain two-byte map."""
    raw = stream.get_data().decode("latin-1")
    found, lengths = {}, set()

    def tokens(block):
        """Hexadecimal strings; lists of them stay together."""
        out, group = [], None
        while block:
            c = block[0]
            if c == "<":
                end = block.find(">")
                digits = "".join(block[1:end].split())
                if len(digits) == 5:           # Some programs write a character beyond FFFF as it is
                    item = chr(int(digits, 16)).encode("utf-16-be")
                else:
                    item = bytes.fromhex(digits + "0" * (len(digits) % 2))
                (out if group is None else group).append(item)
                block = block[end+1:]
                continue
            if c == "[":
                group = []
            elif c == "]" and group is not None:
                out.append(group)
                group = None
            block = block[1:]
        return out
    word = lambda b: b.decode("utf-16-be", "replace")

    def blocks(name):
        for part in raw.split("begin" + name)[1:]:
            yield tokens(part.split("end" + name)[0])
    for items in blocks("codespacerange"):
        lengths |= {len(i) for i in items if isinstance(i, bytes)}
    for items in blocks("bfchar"):
        found.update((a, word(b)) for a, b in zip(items[::2], items[1::2]))
    for items in blocks("bfrange"):
        for low, high, to in zip(items[::3], items[1::3], items[2::3]):
            first = int.from_bytes(low, "big")
            for k in range(min(int.from_bytes(high, "big") - first + 1, 65536)):
                code = (first + k).to_bytes(len(low), "big")
                if isinstance(to, list):
                    if k < len(to):
                        found[code] = word(to[k])
                elif to:
                    last = int.from_bytes(to[-2:], "big") + k
                    found[code] = word(to[:-2] + (last & 0xffff).to_bytes(len(to[-2:]) or 2, "big"))
    return found, lengths, raw


class Face:
    """A font as the PDF describes it: what each code shows and how far it moves the pen."""

    def __init__(self, font, ref, name):
        self.font, self.ref, self.name = font, ref, name
        self.kind = str(font.get("/Subtype", ""))[1:]
        inner = plain(font["/DescendantFonts"])[0].get_object() if self.kind == "Type0" else font
        about = entry(inner, "/FontDescriptor") or {}
        self.base = str(plain(font.get("/BaseFont")) or about.get("/FontName") or "")[1:]
        self.family = self.base.split("+")[-1] or f"font {ref}"
        self.file = next((about[k] for k in ("/FontFile", "/FontFile2", "/FontFile3") if k in about), None)
        self.step, self.ok, self.texts, self.wide, self.why = 1, True, {}, {}, None
        self.seen = {}                         # Text to code, for glyphs known to have a shape
        self.tried = {}                        # Code to whether it draws anything
        self.offered = {}                      # The same for codes that still have to be tried
        encoding = plain(font.get("/Encoding"))
        self.cids = None
        if self.kind == "Type0":
            self.step = 2
            if isinstance(encoding, str):
                self.ok = encoding.endswith("-H") and (
                    encoding == "/Identity-H" or "UCS2" in encoding or "UTF16" in encoding)
                self.cids = None if encoding == "/Identity-H" else {}
            else:
                self._cids(encoding)
            self.default = float(plain(inner.get("/DW", 1000)))
            self._composite(entry(inner, "/W") or [])
        else:
            scale = float(plain(font["/FontMatrix"])[0]) * 1000 if self.kind == "Type3" else 1
            self.default = float(plain(about.get("/MissingWidth", 0))) * scale
            first = int(plain(font.get("/FirstChar", 0)))
            for k, w in enumerate(entry(font, "/Widths") or []):
                self.wide[first + k] = float(plain(w)) * scale
            self._simple(encoding)
        if "/ToUnicode" in font and hasattr(plain(font["/ToUnicode"]), "get_data"):
            texts = cmap(plain(font["/ToUnicode"]))[0]
            fixed = {}
            for code, text in texts.items():   # Some files write two-byte codes for simple fonts
                if len(code) != self.step:
                    code = int.from_bytes(code, "big").to_bytes(4, "big")[-self.step:]
                if text and "\ufffd" not in text and text != "\0":
                    fixed[code] = text
            if self.kind == "Type0":
                self.texts = fixed
            else:
                self.texts.update(fixed)
        for code, text in self.texts.items():
            if self.width(code) or not text.strip():
                self.offered.setdefault(LIGATURES.get(text, text), code)

    def _cids(self, encoding):
        """An embedded character map from codes to glyph numbers."""
        _, lengths, raw = cmap(encoding)
        self.ok = lengths == {2} and not int(plain(encoding.get("/WMode", 0)))
        self.cids = {}
        for name, size in (("cidrange", 3), ("cidchar", 2)):
            for part in raw.split("begin" + name)[1:]:
                items = part.split("end" + name)[0].replace("<", " ").replace(">", " ").split()
                for row in zip(*(items[k::size] for k in range(size))):
                    low, high = int(row[0], 16), int(row[-2], 16)
                    for k in range(min(high - low + 1, 65536)):
                        self.cids[(low + k).to_bytes(2, "big")] = int(row[-1]) + k

    def _composite(self, items):
        items, k = [plain(i) for i in items], 0
        while k < len(items) - 1:
            if isinstance(items[k+1], list):
                for j, w in enumerate(items[k+1]):
                    self.wide[int(items[k]) + j] = float(plain(w))
                k += 2
            else:
                for cid in range(int(items[k]), min(int(items[k+1]), 65535) + 1):
                    self.wide[cid] = float(items[k+2])
                k += 3

    def _simple(self, encoding):
        base = encoding if isinstance(encoding, str) else entry(encoding, "/BaseEncoding")
        symbolic = self.family in ("Symbol", "ZapfDingbats")
        table = charset_encoding.get(base or ("/" + self.family if symbolic else "/StandardEncoding"))
        standard = STANDARD.get(next((k for k in STANDARD if self.family.lower().startswith(k)), None))
        # Without a stated encoding an embedded font follows its own, which is only partly known.
        if table and (base or not self.file):
            self.texts = {bytes([k]): c for k, c in enumerate(table) if c and c.isprintable()}
        if not isinstance(encoding, str):
            code = 0
            for item in entry(encoding, "/Differences") or []:
                item = plain(item)
                if isinstance(item, str):
                    char = adobe_glyphs.get(str(item)) or (
                        chr(int(item[4:8], 16)) if item.startswith("/uni") and len(item) == 8 else None)
                    self.texts.pop(bytes([code & 255]), None)
                    if char:
                        self.texts[bytes([code & 255])] = char
                    code += 1
                else:
                    code = int(item)
        if not self.wide and standard:         # The standard fonts need no widths in the file
            low = self.family.lower()
            bold, slant = "bold" in low, "italic" in low or "oblique" in low
            own = pdf.Font({"helv": ("helv", "hebo", "heit", "hebi"), "tiro": ("tiro", "tibo", "tiit", "tibi"),
                            "cour": ("cour", "cobo", "coit", "cobi")}[standard][bold + 2 * slant])
            self.wide = {c[0]: own.glyph_advance(ord(t)) * 1000 for c, t in self.texts.items()
                         if len(t) == 1 and own.has_glyph(ord(t))}

    def width(self, code):
        key = code[0] if self.step == 1 else int.from_bytes(code, "big") if self.cids is None \
            else self.cids.get(code, -1)
        return self.wide.get(key, self.default)

    def code(self, text):
        for t in (text, *(ALIKE.get(text, "") if len(text) == 1 else ())):
            for table in (self.seen, self.offered):
                if t in table:
                    return table[t]
        return None


# Reading a page ----------------------------------------------------------------------------------

class Glyph:
    __slots__ = ("code", "text", "u", "w", "show", "trace", "k")


class Show:
    """One instruction that draws text, with the state it is drawn in."""


class Shape:
    """One rectangle, line or outline, or a picture."""


class Unit:
    """A letter of a line being set again. `g` is the glyph it already had, if any."""
    __slots__ = ("text", "g", "face", "code", "w", "gap", "u", "look", "fit", "after")

    def __init__(self, text, look, g=None, gap=None):
        self.text, self.look, self.g, self.gap = text, look, g, gap
        self.face, self.code, self.w, self.u = None, None, 0, None
        self.fit = (1, 1, 0)                   # Size, width and stroke of a stand-in letter
        if g:
            self.face, self.code, self.w, self.u = g.show.face, g.code, g.w, g.u

    @property
    def space(self):
        return not self.text.strip()


class Region:
    """Text in one style on one line. This is what a person selects and edits."""

    def __init__(self, glyphs):
        self.glyphs, first = glyphs, glyphs[0].show
        self.show, self.d, self.n, self.em, self.per = first, first.d, first.n, first.em, first.per
        for g in glyphs:                       # A stand-in does not speak for its line
            if not g.show.face.name.startswith("GE"):
                self.show, self.em, self.per = g.show, g.show.em, g.show.per
                break
        self.look, self.v = self.show.look, glyphs[0].show.v
        self._units()

    def _units(self):
        gaps = [b.u - a.u - a.w for a, b in zip(self.glyphs, self.glyphs[1:]) if a.text.strip() and b.text.strip()]
        near = [g for g in gaps if g < WIDE * self.em]
        own = self.show.tc * self.show.along
        self.track = own if len(near) < 4 else median(near)
        if abs(self.track - own) < KERNED * self.em:
            self.track = own
        self.units, last = [], None
        for g in self.glyphs:
            gap = g.u - last.u - last.w if last else None
            if last and last.text.strip() and g.text.strip() and gap - self.track > GAP * self.em:
                space = Unit(" ", self)        # Many exporters write a space as a gap
                space.gap, space.w, space.u = 0, gap, last.u + last.w
                self.units.append(space)
                gap = 0
            self.units.append(Unit(g.text, self, g, gap))
            last = g
        a, b = 0, len(self.units)
        while a < b and self.units[a].space:
            a += 1
        while b > a and self.units[b-1].space:
            b -= 1
        self.core = a, b
        self.text = "".join(u.text for u in self.units[a:b])
        inner = self.units[a:b]
        self.x0, self.x1 = (inner[0].u, inner[-1].u + inner[-1].w) if inner else (0, 0)
        self.box = pdf.Rect()
        for u in inner:
            if u.g:
                self.box |= pdf.Rect(u.g.trace[3])
        self.words = [(b.u + b.w + c.gap - (a.u + a.w)) for a, b, c in zip(inner, inner[1:], inner[2:])
                      if b.space and not a.space and not c.space]


class Piece:
    """Regions that follow each other on a line and move together."""

    def __init__(self, regions):
        self.regions = regions
        self.x0, self.x1 = min(r.x0 for r in regions), max(r.x1 for r in regions)
        main = max(regions, key=lambda r: len(r.text))
        self.main, self.em, self.v, self.d, self.n = main, main.em, main.v, main.d, main.n
        self.box = pdf.Rect()
        for r in regions:
            self.box |= r.box
        self.units = [u for r in regions for u in r.units]
        for a, b in zip(regions, regions[1:]):
            b.units[0].gap = b.units[0].u - a.units[-1].u - a.units[-1].w
        self.words = sum((r.words for r in regions), [])


class Model:
    """Everything drawn on a page, with the instructions that draw it."""

    def __init__(self, data, page):
        self.page, self.data = page, data
        self.reader = PdfReader(BytesIO(data))
        self.source = self.reader.pages[page.number]
        self.trace = scan(page)
        self.faces, self.shows, self.shapes, self.holes, self.streams = {}, [], [], [], {}
        stream = self.source.get_contents()
        require(stream is not None, "No text stream on this page.")
        base = tuple(page.transformation_matrix)
        state = dict(ctm=base, face=None, tfs=0, tc=0, tw=0, th=1, tl=0, rise=0, tr=0, lw=1,
                     fill=((), b"g"), stroke=((), b"G"), fills=(), strokes=(), clip=(-1e9, -1e9, 1e9, 1e9), frame=None)
        self._walk(stream, self._inherited("/Resources") or DictionaryObject(), state, (), 0)
        self._align()
        self._group()

    def _inherited(self, key):
        node = self.source
        for _ in range(64):
            if entry(node, key) is not None:
                return entry(node, key)
            if "/Parent" not in node:
                return None
            node = plain(node["/Parent"])

    def face(self, resources, name):
        fonts = entry(resources, "/Font") or {}
        if name not in fonts:
            return None
        raw = fonts.raw_get(name) if hasattr(fonts, "raw_get") else fonts[name]
        return self._face(raw, str(name)[1:])

    def _face(self, raw, name):
        ref = getattr(raw, "idnum", None)
        key = ref or id(raw)
        if key not in self.faces:
            self.faces[key] = Face(plain(raw), ref, name)
        return self.faces[key]

    def _walk(self, stream, resources, state, path, depth):
        ops = list(stream.operations)
        self.streams[path] = dict(ops=ops, resources=resources)
        tm = line = (1, 0, 0, 1, 0, 0)
        stack, marks, points, last, clipping = [], [], [], None, False
        start = here = (0, 0)

        def subpath(i, coords, shut=False):
            points.append(dict(ops=[(i, k) for k in range(len(coords))], at=list(coords), shut=shut))
        for i, (args, op) in enumerate(ops):
            if op == b"q":
                stack.append(dict(state))
            elif op == b"Q":
                state = stack.pop() if stack else state
            elif op == b"cm":
                state["ctm"] = mul([float(a) for a in args], state["ctm"])
            elif op == b"BT":
                tm = line = (1, 0, 0, 1, 0, 0)
                last = None
            elif op in (b"Tc", b"Tw", b"TL", b"Ts", b"Tr", b"w"):
                state[{b"Tc": "tc", b"Tw": "tw", b"TL": "tl", b"Ts": "rise", b"Tr": "tr", b"w": "lw"}[op]] = float(args[0])
            elif op == b"Tz":
                state["th"] = float(args[0]) / 100
            elif op == b"Tf":
                state["face"], state["tfs"] = self.face(resources, args[0]), float(args[1])
            elif op == b"gs":
                more = entry(entry(resources, "/ExtGState"), args[0]) or {}
                if "/LW" in more:
                    state["lw"] = float(plain(more["/LW"]))
                if "/Font" in more:
                    font = plain(more["/Font"])
                    state["face"], state["tfs"] = self._face(font[0], "gs"), float(font[1])
            elif op in COLOURS or op in COLOURS.values():
                kind = "fill" if op in COLOURS else "stroke"
                if op.lower() == b"cs":
                    state[kind + "s"] = (args, op)
                elif op.lower() not in (b"sc", b"scn"):
                    state[kind + "s"] = ()
                state[kind] = (args, op)
            elif op in (b"Td", b"TD", b"Tm", b"T*"):
                if op == b"Tm":
                    line = tuple(float(a) for a in args)
                else:
                    if op == b"TD":
                        state["tl"] = -float(args[1])
                    x, y = (0, -state["tl"]) if op == b"T*" else (float(args[0]), float(args[1]))
                    line = mul((1, 0, 0, 1, x, y), line)
                tm, last = line, None
            elif op in (b"Tj", b"TJ", b"'", b'"'):
                if op in (b"'", b'"'):
                    if op == b'"':
                        state["tw"], state["tc"] = float(args[0]), float(args[1])
                    line = tm = mul((1, 0, 0, 1, 0, -state["tl"]), line)
                    last = None
                if last:
                    last.chained = True        # The next text starts where this one ends
                parts = args[0] if op == b"TJ" else [args[-1]]
                tm, last = self._show(parts, state, tm, line, path, i, list(marks))
            elif op in (b"BDC", b"BMC"):
                marks.append(i if op == b"BDC" else None)
            elif op == b"EMC":
                marks = marks[:-1]
            elif op == b"re":
                x, y, w, h = (float(a) for a in args)
                points.append(dict(ops=[(i, "re")], at=[(x, y), (x+w, y), (x+w, y+h), (x, y+h)], shut=True))
                start = here = x, y
            elif op == b"m":
                start = here = float(args[0]), float(args[1])
                subpath(i, [here])
            elif op in (b"l", b"c", b"v", b"y"):
                more = [(float(args[k]), float(args[k+1])) for k in range(0, len(args), 2)]
                if points:
                    points[-1]["ops"] += [(i, k) for k in range(len(more))]
                    points[-1]["at"] += more
                    here = more[-1]
            elif op in (b"W", b"W*"):
                clipping = True
            elif op in (b"f", b"F", b"f*", b"S", b"s", b"B", b"B*", b"b", b"b*", b"n"):
                if op != b"n":
                    for p in points:
                        self._shape(p, op, state, path, i)
                if clipping and points:
                    if len(points) > 1:        # Underlines leave out letters that hang below them
                        for p in points:
                            self._shape(p, b"f", state, path, i, self.holes)
                    x0, y0, x1, y1 = hull([at(state["ctm"], *q) for p in points for q in p["at"]])
                    a = state["clip"]
                    lone = len(points) == 1 and points[0]["ops"][0][1] == "re"
                    state["frame"] = dict(path=path, op=points[0]["ops"][0][0], outer=a, ctm=state["ctm"]) if lone else None
                    state["clip"] = max(a[0], x0), max(a[1], y0), min(a[2], x1), min(a[3], y1)
                points, clipping = [], False
            elif op == b"INLINE IMAGE":
                self._picture(state, path, i)
            elif op == b"Do":
                item = entry(entry(resources, "/XObject"), args[0]) or {}
                if item.get("/Subtype") == "/Image":
                    self._picture(state, path, i)
                elif item.get("/Subtype") == "/Form" and depth < 12:
                    own = dict(state)
                    if "/Matrix" in item:
                        own["ctm"] = mul([float(plain(v)) for v in plain(item["/Matrix"])], own["ctm"])
                    if "/BBox" in item:
                        a, b, c, d = (float(plain(v)) for v in plain(item["/BBox"]))
                        x0, y0, x1, y1 = hull([at(own["ctm"], *p) for p in ((a, b), (c, b), (c, d), (a, d))])
                        k = own["clip"]
                        own["frame"] = dict(path=(*path, i), op=None, outer=k, ctm=own["ctm"])
                        own["clip"] = max(k[0], x0), max(k[1], y0), min(k[2], x1), min(k[3], y1)
                    self._walk(ContentStream(item, self.reader), entry(item, "/Resources") or resources, own, (*path, i), depth + 1)

    def _picture(self, state, path, i):
        s = Shape()
        s.path, s.ops, s.op, s.stroke, s.points, s.frame = path, [], i, False, [], state["frame"]
        s.box, s.kind, s.lw = hull([at(state["ctm"], *p) for p in ((0, 0), (1, 0), (1, 1), (0, 1))]), "image", 0
        self.shapes.append(s)

    def _shape(self, p, op, state, path, i, into=None):
        s = Shape()
        s.path, s.ops, s.op, s.ctm = path, p["ops"], i, state["ctm"]
        s.stroke = op in (b"S", b"s")
        scale = abs(s.ctm[0]*s.ctm[3] - s.ctm[1]*s.ctm[2]) ** .5
        s.lw = state["lw"] * scale if s.stroke else 0
        s.points = [at(s.ctm, *q) for q in p["at"]]
        s.box = hull(s.points)
        s.kind = "path" if len(p["at"]) > 5 else "line"
        s.frame = state["frame"]
        c = state["clip"]
        s.shown = s.box[0] <= c[2] and s.box[2] >= c[0] and s.box[1] <= c[3] and s.box[3] >= c[1]
        if s.shown:
            (self.shapes if into is None else into).append(s)

    def _show(self, parts, state, tm, line, path, i, marks):
        """Place the glyphs of one instruction. Returns the pen's new matrix and the record."""
        s = Show()
        face, tfs, th = state["face"], state["tfs"], state["th"]
        require(face is not None, "Unresolved font reference.")
        m = mul(tm, state["ctm"])
        s.face, s.path, s.op, s.marks, s.chained, s.state = face, path, i, marks, False, dict(state)
        s.tfs, s.th, s.tc, s.tw, s.tr = tfs, th, state["tc"], state["tw"], int(state["tr"])
        k = (m[0]**2 + m[1]**2) ** .5
        sign = 1 if tfs * th >= 0 else -1
        s.along = th * k * sign                # Page distance of one unit of character spacing
        s.d = (m[0] / k * sign, m[1] / k * sign) if k else (1, 0)
        s.d = tuple(0. if abs(v) < 1e-6 else round(v, 6) for v in s.d)
        s.n = -s.d[1], s.d[0]
        s.per = abs(tfs * th) * k              # Page width of one font size
        s.em = abs(tfs) * abs(m[0]*m[3] - m[1]*m[2]) / k if k else 0
        s.text_scale = abs(tm[0]*tm[3] - tm[1]*tm[2]) ** .5 * abs(tfs)
        s.slant = round((m[0]*m[2] + m[1]*m[3]) / (k*k), 3) if k else 0
        x0, y0 = at(m, 0, state["rise"])
        s.start, s.v = x0*s.d[0] + y0*s.d[1], x0*s.n[0] + y0*s.n[1]
        s.tm, s.line = tm, line
        s.clip, s.frame, s.glyphs, x = state["clip"], state["frame"], [], 0.
        s.raw = len(self.shows)
        for part in parts:
            if not isinstance(part, (bytes, str)):
                x -= float(part) / 1000 * tfs * th
                continue
            raw = part.original_bytes
            for j in range(0, len(raw) - len(raw) % face.step, face.step):
                g = Glyph()
                g.code, g.show, g.trace, g.k = raw[j:j+face.step], s, None, len(s.glyphs)
                wide = face.width(g.code)
                g.u, g.w = s.start + x * k * sign, wide / 1000 * s.per
                g.text = face.texts.get(g.code, "")
                x += (wide / 1000 * tfs + s.tc + (s.tw if g.code == b" " else 0)) * th
                s.glyphs.append(g)
        s.end = s.start + x * k * sign
        s.look = (face.family, round(s.em, 2), round(s.per, 2), s.slant, s.tr,
                  tuple(str(a) for a in state["fill"][0]), state["fill"][1], s.d)
        self.shows.append(s)
        return mul((1, 0, 0, 1, x, 0), tm), s

    def _align(self):
        """Match what was read with what the renderer painted, to know which glyphs really show."""
        places, cursor = {}, 0
        for i, c in enumerate(self.trace):
            places.setdefault((round(c[2][0]), round(c[2][1])), []).append(i)

        def fits(i, s):
            if i + len(s.glyphs) > len(self.trace):
                return False
            for g, c in ((s.glyphs[0], self.trace[i]), (s.glyphs[-1], self.trace[i+len(s.glyphs)-1])):
                x, y = g.u*s.d[0] + s.v*s.n[0], g.u*s.d[1] + s.v*s.n[1]
                if abs(x - c[2][0]) + abs(y - c[2][1]) > .06 + s.em * (.004 + .0006 * len(s.glyphs)):
                    return False
            return True
        for s in self.shows:
            if not s.glyphs:
                continue
            found = cursor if fits(cursor, s) else None
            if found is None:
                g = s.glyphs[0]
                x, y = g.u*s.d[0] + s.v*s.n[0], g.u*s.d[1] + s.v*s.n[1]
                near = [i for a in (-1, 0, 1) for b in (-1, 0, 1)
                        for i in places.get((round(x) + a, round(y) + b), ()) if i >= cursor and fits(i, s)]
                found = min(near, default=None)
            if found is None:
                continue
            for g, c in zip(s.glyphs, self.trace[found:]):
                g.trace = c
                if not g.text and c[0] not in (65533, 0) and (c[0] > 31):
                    g.text = chr(c[0])
                g.text = LIGATURES.get(g.text, g.text)
                if g.text == "\xa0" or g.text and not g.text.strip():
                    g.text = " "
                if c[1] > 0 and g.text:
                    s.face.seen.setdefault(g.text, g.code)
            s.first = found
            cursor = found + len(s.glyphs)

    def _seen(self, g):
        s, c = g.show, g.trace
        if c is None or s.tr in (3, 7) or not c[9] or not s.face.ok or not g.text or not g.text.isprintable():
            return False
        return c[1] > 0 or not g.text.strip()

    def _group(self):
        """Join glyphs into regions, and regions that follow each other into pieces."""
        rows = []
        self.walls, self.dots = {}, {}         # Glyphs of dotted leaders

        def joins(a, b):
            """Whether glyph `b` continues the text that ends with glyph `a`."""
            s, t = a.show, b.show
            if s.d != t.d or abs(s.v - t.v) > .03 * s.em:
                return False
            guest = s.face.name.startswith("GE") or t.face.name.startswith("GE")
            if s.look != t.look and not (guest and s.look[5:] == t.look[5:]):
                return False
            em = max(s.em, t.em)
            return -.4 * em < b.u - a.u - a.w < self._limit(s, em)
        for s in self.shows:
            for g in s.glyphs:
                if not self._seen(g):
                    continue
                if rows and joins(rows[-1][-1], g) and (g.text.strip() or rows[-1][-1].show.look == g.show.look or True):
                    rows[-1].append(g)
                else:
                    rows.append([g])
        rows = [part for row in rows for part in self._columns(row)]
        self.places = sorted((g.u + g.w / 2, g.show.v, g.show.d) for row in rows for g in row if g.text.strip())
        # Files may draw a line in any order, for example all bold words last.
        rows.sort(key=lambda r: (r[0].show.d, round(r[0].show.v, 1), r[0].u))
        merged = []
        for row in rows:
            if merged and joins(merged[-1][-1], row[0]) and not self._wall(merged[-1][-1], row[0]) \
                    and not self._raised(merged[-1][-1], row[0]):
                merged[-1].extend(row)
            else:
                merged.append(row)
        regions = [Region(part) for row in merged for part in self._dotted(row)]
        self.fills = [Piece([r]) for r in regions if r.glyphs[0] in self.dots]
        regions = [r for r in regions if r.glyphs[0] not in self.dots]
        self.loose = [r for r in regions if not r.text]
        regions = [r for r in regions if r.text]
        self.regions, self.twins = [], {}
        for r in sorted(regions, key=lambda r: min(g.trace is not None and g.show.first + g.k for g in r.glyphs)):
            # Print twice, slightly apart, makes a cheap bold or a shadow. Both copies are one text.
            twin = next((o for o in self.regions if o.text == r.text and o.d == r.d and abs(o.em - r.em) < .1
                         and abs(o.x0 - r.x0) < .15 * r.em and abs(o.v - r.v) < .15 * r.em), None)
            if twin:
                self.twins.setdefault(twin, []).append(r)
            else:
                self.regions.append(r)
        self._pieces()

    def _dotted(self, row):
        """Set dots apart that lead from one text to another, as in a list of contents."""
        parts, k = [[]], 0
        while k < len(row):
            end = k
            while end < len(row) and row[end].text in (".", " ", "\u00b7", "\u2026"):
                end += 1
            if sum(g.text != " " for g in row[k:end]) > 3:
                self.dots.update(dict.fromkeys(row[k:end], True))
                parts += [row[k:end], []]
                k = end
            else:
                parts[-1].append(row[k])
                k += 1
        return [p for p in parts if p]

    def _raised(self, a, b):
        """Whether a small raised or lowered letter stands between two glyphs of a line."""
        s = a.show
        low, high = bisect(self.places, (a.u + a.w,)), bisect(self.places, (b.u,))
        return any(d == s.d and .03 * s.em < abs(v - s.v) < .7 * s.em for _, v, d in self.places[low:high])

    def _limit(self, s, em):
        space = s.face.width(s.face.code(" ") or b"") / 1000 * s.per if s.face.code(" ") else 0
        return max(WIDE * em, 1.7 * space) + max(0, s.tc * s.along)

    def _columns(self, row):
        """Split at gaps that separate columns. Runs of real spaces count as gaps too."""
        parts, last = [[]], None
        inner = [b.u - a.u - a.w for a, b in zip(row, row[1:]) if a.text.strip() and b.text.strip()]
        track = max(0, median(inner)) if len(inner) > 3 else 0
        for g in row:
            if g.text.strip():
                if last and (g.u - last.u - last.w > self._limit(g.show, g.show.em) + track
                             or self._wall(last, g)):
                    parts.append([])
                last = g
            parts[-1].append(g)
        return [p for p in parts if p]

    def _wall(self, a, b):
        """Whether a vertical rule stands between two glyphs."""
        s = a.show
        if s.d != (1, 0):
            return False
        key = round(s.v, 1)
        if key not in self.walls:
            self.walls[key] = [
                x for o in self.shapes if o.kind != "image" and o.box[3] - o.box[1] > .8 * s.em
                and o.box[1] < s.v - .3 * s.em and o.box[3] > s.v - .2 * s.em and (
                    o.box[2] - o.box[0] < .15 * s.em or o.box[3] - o.box[1] > 2.2 * s.em or self._grid(o))
                for x in ((o.box[0], o.box[2]) if o.kind == "line" else ())]
        mid0, mid1 = a.u + a.w - .02 * s.em, b.u + .02 * s.em
        return any(mid0 <= x <= mid1 for x in self.walls[key]) and mid1 - mid0 > .12 * s.em

    def _pieces(self):
        self.pieces, self.piece = [], {}
        order = sorted(self.regions, key=lambda r: (r.d, r.x0))
        left = {r: self.outer(r) for r in order}
        used = set()
        for r in order:
            if r in used:
                continue
            chain = [r]
            while True:
                a = chain[-1]
                best = None
                for b in order:
                    if b in used or b in chain or b.d != r.d or abs(b.v - a.v) > .55 * max(a.em, b.em):
                        continue
                    big = max(a.em, b.em)
                    gap = left[b][0] - left[a][1]
                    if -.3 * big < b.x0 - a.x1 and gap < max(self._limit(a.show, a.em), self._limit(b.show, b.em)) \
                            and not self._wall(a.glyphs[-1], b.glyphs[0]) and (best is None or b.x0 < best.x0):
                        best = b
                if best is None or max(best.em, a.em) > 2.6 * min(best.em, a.em):
                    break
                chain.append(best)
            used |= set(chain)
            piece = Piece(chain)
            self.pieces.append(piece)
            self.piece.update(dict.fromkeys(chain, piece))

    # What belongs to a text ---------------------------------------------------------------------

    def span(self, s, r):
        """Extent of a shape along and across a region's line, measured from its baseline."""
        points = s.points or [(s.box[0], s.box[1]), (s.box[2], s.box[3])]
        us = [x*r.d[0] + y*r.d[1] for x, y in points]
        vs = [x*r.n[0] + y*r.n[1] - r.v for x, y in points]
        return min(us), max(us), min(vs) - s.lw / 2, max(vs) + s.lw / 2

    def decor(self, r):
        """Underlines, strokes through the text and marked backgrounds of a region."""
        if not hasattr(r, "decor"):
            r.decor = []
            for s in self.shapes:
                if s.kind == "image" or s.box[0] > r.box.x1 + r.em or s.box[2] < r.box.x0 - r.em \
                        or s.box[1] > r.box.y1 + r.em or s.box[3] < r.box.y0 - r.em:
                    continue
                a, b, top, foot = self.span(s, r)
                thin = foot - top < .16 * r.em
                if thin and not (-1.1 * r.em < top and foot < .5 * r.em) or b - a < .1 * r.em:
                    continue
                if thin and self.snaps(r, a, b, .12, s):
                    r.decor.append((s, "rule"))
                elif not thin and top < -.55 * r.em and foot > 0 and foot - top < 2.2 * r.em and \
                        self.snaps(r, a, b, .75) and not self._grid(s):
                    r.decor.append((s, "box"))
        return r.decor

    def snaps(self, o, a, b, slack, s=None):
        """Whether a shape from `a` to `b` begins and ends with words of a text."""
        em = o.em
        if a < o.x0 - slack * em or b > o.x1 + slack * em:
            return False
        if not any(not u.space and a - .05 * em <= u.u + u.w / 2 <= b + .05 * em for u in o.units):
            return False
        solid = [None, *o.units, None]
        begins = [u.u for t, u in zip(solid, solid[1:]) if u and (t is None or t.space or u.space or t.look is not u.look)]
        ends = [t.u + t.w for t, u in zip(solid, solid[1:]) if t and (u is None or t.space or u.space or t.look is not u.look)]
        if s is not None:                      # Underlines may stop at each letter that hangs below
            parts = sorted(self.span(k, o) for k in self.shapes if k.kind == "line" and k.stroke == s.stroke
                           and abs(k.box[1] - s.box[1]) < .02 * em and abs(k.box[3] - s.box[3]) < .02 * em)
            for x0, x1, *_ in parts:
                if b < x0 < b + .9 * em:
                    b = x1
            for x0, x1, *_ in reversed(parts):
                if a - .9 * em < x1 < a:
                    a = x0
        near = lambda x, places, sign: any(-.12 * em <= sign * (x - e) <= max(.12, slack) * em for e in places)
        return near(a, begins, -1) and near(b, ends, 1)

    def leaders(self, o):
        """Thin rules on the baseline that start or end beside a text, as in a list of contents."""
        found = []
        for s in self.shapes:
            if s.kind != "image" and s.box[0] <= o.box.x1 + o.em * 1.2 and s.box[2] >= o.box.x0 - o.em * 1.2:
                a, b, top, foot = self.span(s, o)
                if foot - top < .16 * o.em and b - a > 2 * o.em and -.3 * o.em < top and foot < .35 * o.em and (
                        -.1 * o.em < a - o.x1 < 1.2 * o.em or -.1 * o.em < o.x0 - b < 1.2 * o.em):
                    found.append(s)
        return found

    def dotted(self, o):
        """Small dots drawn as shapes beside a text: (dots in order, whether they are to its right)."""
        dots = []
        for s in self.shapes:
            if s.kind != "image" and s.box[2] - s.box[0] < .3 * o.em and s.box[3] - s.box[1] < .3 * o.em:
                a, b, top, foot = self.span(s, o)
                if -.3 * o.em < top and foot < .35 * o.em:
                    dots.append((a, b, s))
        dots.sort(key=lambda t: t[:2])
        for right in (True, False):
            row = [t for t in dots if t[0] > o.x1 - .1 * o.em] if right else \
                [t for t in reversed(dots) if t[1] < o.x0 + .1 * o.em]
            if len(row) < 5 or abs(row[0][0] - o.x1 if right else o.x0 - row[0][1]) > 1.5 * o.em:
                continue
            step = abs(row[1][0] - row[0][0])
            end = next((k for k in range(1, len(row)) if abs(abs(row[k][0] - row[k-1][0]) - step) > .1 * step), len(row))
            if end > 4 and 0 < step < o.em:
                yield row[:end], right

    def _grid(self, s):
        """Whether a rectangle has neighbours of its own height, as the cells of a table do."""
        x0, y0, x1, y1 = s.box
        return any(o is not s and o.kind == "line" and abs(o.box[1] - y0) < .6 and abs(o.box[3] - y1) < .6 and
                   (abs(o.box[0] - x1) < 1.2 or abs(o.box[2] - x0) < 1.2) for o in self.shapes)

    def outer(self, r):
        ends = [self.span(s, r)[:2] for s, kind in self.decor(r) if kind == "box"]
        return min([r.x0] + [a for a, _ in ends]), max([r.x1] + [b for _, b in ends])


# Setting a line again ------------------------------------------------------------------------------

class Spacing:
    """Pair spacing of one typeface: learned from the page, then from the font's own table."""

    def __init__(self, model, family, table=None):
        found, self.table = {}, table
        self.apart = set()                     # Letters printed one by one that could be a ligature
        for r in model.regions:
            if r.show.face.family != family:
                continue
            for a, b in zip(r.units, r.units[1:]):
                if a.space or b.space or not a.g or not b.g:
                    continue
                found.setdefault((a.text[-1], b.text[0]), []).append((b.gap - r.track) / r.per)
                self.apart.add(a.text + b.text)
        self.pairs = {k: median(v) for k, v in found.items()}
        strong = [abs(v) > KERNED for v in self.pairs.values()]
        self.active = any(strong)
        if table:
            told = {k: table(*k) for k in self.pairs}
            signs = [(abs(v), abs(self.pairs[k] - v) < abs(self.pairs[k])) for k, v in told.items() if abs(v) > .003]
            if signs:
                self.active = sum(w for w, sure in signs if sure) * 2 > sum(w for w, _ in signs)
            elif not any(strong):              # Nothing on the page tells: go by who made the file
                maker = " ".join(str(model.page.parent.metadata.get(k)) for k in ("producer", "creator")).lower()
                self.active = any(w in maker for w in ("skia", "quartz", "indesign", "tex", "cairo", "prince",
                                                       "illustrator", "weasy", "typst", "quark", "affinity"))
            if not self.active:
                self.table = None

    def kern(self, a, b):
        a, b = a[-1], b[0]
        if not self.active:
            return 0
        if (a, b) in self.pairs:
            v = self.pairs[a, b]
            return v if abs(v) > KERNED / 2 else 0
        if self.table:
            return self.table(a, b)
        # Without a table, letters of the same outline tell.
        lefts = next((s for s in LEFT if a in s), a)
        rights = next((s for s in RIGHT if b in s), b)
        near = [v for (x, y), v in self.pairs.items() if x in lefts and y in rights]
        return median(near) if near and abs(median(near)) > KERNED else 0


def matches(a, b):
    """Pairs of equal items in order: the longest common subsequence."""
    head = 0
    while head < min(len(a), len(b)) and a[head] == b[head]:
        head += 1
    tail = 0
    while tail < min(len(a), len(b)) - head and a[-1-tail] == b[-1-tail]:
        tail += 1
    n, m = len(a) - head - tail, len(b) - head - tail
    best = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best[i][j] = best[i+1][j+1] + 1 if a[head+i] == b[head+j] else max(best[i+1][j], best[i][j+1])
    out, i, j = [(k, k) for k in range(head)], 0, 0
    while i < n and j < m:
        if a[head+i] == b[head+j]:
            out.append((head + i, head + j))
            i, j = i + 1, j + 1
        elif best[i+1][j] >= best[i][j+1]:
            i += 1
        else:
            j += 1
    return out + [(len(a) - tail + k, len(b) - tail + k) for k in range(tail)]


class Edit:
    """New positions and letters for some lines of a page."""

    def __init__(self, model, font=None, kerns=None):
        self.model, self.font, self.kerns = model, font, kerns
        self.lines = {}                        # Piece to its new units
        self.fonts = {}                        # Typeface to its pair spacing
        self.others = None

    # Letters ------------------------------------------------------------------------------------

    def spacing(self, r):
        face = r.show.face
        if face.family not in self.fonts:
            table = self.kerns(face.family, face.file.get_data() if face.file is not None else None) \
                if self.kerns else None
            self.fonts[face.family] = Spacing(self.model, face.family, table)
        return self.fonts[face.family]

    def _kin(self, r):
        """Fonts that carry letters of the region's typeface, nearest first."""
        own = [r.show.face] + [u.face for u in r.units if u.face]
        kin = [f for f in self.model.faces.values() if f.family == r.show.face.family and f.ok]
        out = []
        for f in own + kin:
            if f not in out:
                out.append(f)
        return out

    def _elsewhere(self, r):
        """The same typeface as embedded for other pages, which may hold other letters."""
        if self.others is None:
            self.others, known = [], {f.ref for f in self.model.faces.values()}
            doc = self.model.page.parent
            for n in range(min(len(doc), 200)):
                for ref, _, kind, base, *_ in doc.get_page_fonts(n):
                    if ref and ref not in known:
                        known.add(ref)
                        self.others.append((ref, base.split("+")[-1]))
        for ref, base in self.others:
            if base == r.show.face.family:
                raw = self.model.reader.get_object(ref)
                try:
                    face = Face(raw, ref, "")
                except Exception:
                    continue
                if face.ok and face.file is not None and face.kind != "Type3":
                    yield face

    def _find(self, r, text, near=None):
        """(font, code) that draws some text in the region's typeface."""
        faces = self._kin(r)
        if near in faces:
            faces.insert(0, near)
        for f in faces:
            if text in f.seen:
                return f, f.seen[text]
        for some in (faces, self._elsewhere(r)):
            for f in some:
                code = f.code(text)
                if code is not None and (code in f.seen.values() or self._real(f, code)):
                    return f, code
        return None

    def _real(self, face, code):
        """Whether a font really has a shape for a code. Cut-down fonts keep empty places."""
        if code not in face.tried:
            face.tried[code] = face.ref is not None and (
                face.texts.get(code, "") == " " or drawn(self.model.data, face, code))
        return face.tried[code]

    def _ligatures(self, r):
        if r.track > .03 * r.em:
            return []
        apart = self.spacing(r).apart
        return sorted({t for f in self._kin(r) for t in (*f.seen, *(t for t, c in f.offered.items() if len(t) > 1 and self._real(f, c)))
                       if len(t) > 1 and t.isalpha() and t not in apart}, key=len, reverse=True)

    def respell(self, r, value):
        """The region's units with its text changed, keeping every letter that stays."""
        a, b = r.core
        old, new, bound = r.units[a:b], [], {}
        words, start = [], 0                   # Old words as (first unit, end)
        for k in range(len(old) + 1):
            if k == len(old) or old[k].space:
                words.append((start, k))
                start = k + 1
        texts = ["".join(u.text for u in old[i:j]) for i, j in words]
        fresh = value.split(" ")
        pairs = [(-1, -1)] + matches(texts, fresh) + [(len(texts), len(fresh))]
        hunks = []                             # (old units, new text) that differ
        for (i, j), (i1, j1) in zip(pairs, pairs[1:]):
            if i1 - i == 1 and j1 - j == 1:
                continue
            if i1 - i == j1 - j:
                hunks += [(*words[i+k], fresh[j+k]) for k in range(1, i1 - i)]
                continue
            x, y = words[i][1] if i >= 0 else 0, words[i1][0] if i1 < len(words) else len(old)
            middle = " ".join(fresh[j+1:j1])
            # Take the spaces around the words along, so that their number comes out right.
            first, final = i < 0, i1 == len(words)
            hunks.append((x, y, " ".join(([] if first else [""]) + ([middle] if middle else []) +
                                         ([] if final else [""])) if middle or not (first or final) else ""))
            if not middle and not (first or final):
                hunks[-1] = x, y, " "
        ligs, done, last = self._ligatures(r), [], 0
        for x, y, text in hunks:
            done += old[last:x]
            part = old[x:y]
            head = 0
            while head < len(part) and text.startswith(part[head].text):
                text = text[len(part[head].text):]
                head += 1
            tail = 0
            while tail < len(part) - head and text.endswith(part[-1-tail].text) and text:
                text = text[:-len(part[-1-tail].text)]
                tail += 1
            x, y, done = x + head, y - tail, done + part[:head]

            def crosses(left, right):
                return any(left.endswith(t[:k]) and right.startswith(t[k:]) for t in ligs for k in range(1, len(t)))
            if text or x < y:
                while done and x > 0 and crosses("".join(u.text for u in done[-3:]),
                                                 text + "".join(u.text for u in old[y:y+3])):
                    text, x = done.pop().text + text, x - 1
                while y < len(old) and text and crosses(text[-3:], "".join(u.text for u in old[y:y+3])):
                    text, y = text + old[y].text, y + 1
            hunk = []
            while text:
                piece = next((t for t in ligs if text.startswith(t)), text[0])
                hunk.append(Unit(piece, r))
                text = text[len(piece):]
            bound[x, y] = len(done), len(done) + len(hunk)
            done, last = done + hunk, y
        done += old[last:]
        kept = {id(u) for u in old}
        done = [self.copy(u) if id(u) in kept else u for u in done]
        lead, trail = [self.copy(u) for u in r.units[:a]], [self.copy(u) for u in r.units[b:]]
        r.hunks = [(x + a, y + a, c + a, d + a) for (x, y), (c, d) in bound.items()]
        result = lead + done + trail
        self._dress(r, result)
        return result

    @staticmethod
    def copy(u):
        c = Unit(u.text, u.look, None, u.gap)
        c.g, c.face, c.code, c.w, c.u, c.fit = u.g, u.face, u.code, u.w, u.u, u.fit
        return c

    def blank(self, r):
        """A space like the others of its line, or of the nearest line in the same style."""
        def find(o):
            k = next((k for k, u in enumerate(o.units[:-1]) if u.space and o.core[0] < k < o.core[1]), None)
            return None if k is None else (o.units[k], o.units[k+1])
        r.known = getattr(r, "known", None) or find(r) or next(filter(None, (find(o) for o in sorted(
            (o for o in self.model.regions if o.look[:4] == r.look[:4]), key=lambda o: abs(o.v - r.v)))), None)
        space = Unit(" ", r)
        wide = median(r.words) if r.words else None
        if r.known:
            like, after = r.known
            space.face, space.code = like.face, like.code
            space.w, space.gap = like.w, like.gap or 0
            total = like.w + (like.gap or 0) + (after.gap or 0)
            space.after = (after.gap or 0) + (wide - total if wide else 0)
        else:
            found = self._find(r, " ")
            if found:
                space.face, space.code = found
                space.w = space.face.width(space.code) / 1000 * r.per
                space.gap = r.track
                space.after = r.track + r.show.tw * r.show.along * (space.code == b" ")
            else:
                space.w, space.gap, space.after = .25 * r.per, r.track, 0
        return space

    def _dress(self, r, units):
        """Give new letters a font, a width and the space before them."""
        lost, after = set(), {}
        for k, u in enumerate(units):
            if u.g or u.w:
                continue
            if u.space:
                like = self.blank(r)
                u.face, u.code, u.w, u.gap = like.face, like.code, like.w, like.gap
                after[id(u)] = like.after
                continue
            near = next((v.face for v in reversed(units[:k]) if v.face), None)
            found = self._find(r, u.text, near)
            if found is None and self.font:
                found = self._stand_in(r, u)
            if found is None:
                lost |= set(u.text)
                continue
            u.face, u.code = found
            u.w = u.face.width(u.code) / 1000 * r.per * u.fit[0] * u.fit[1]
        if lost:
            raise MissingLetters(sorted(lost))
        spacing = self.spacing(r)
        for a, b in zip([None] + units, units):
            if a is None:
                b.gap = r.units[0].gap
            elif a.g and b.g and r.units and self._next(r, a, b):
                continue
            elif a.space and not b.space:
                b.gap = after[id(a)] if id(a) in after else self._after(r, a)
            elif b.space:
                b.gap = b.gap if b.g is None and id(b) in after else self.blank(r).gap
            else:
                own = a.fit == b.fit == (1, 1, 0)
                b.gap = r.track + (spacing.kern(a.text, b.text) * r.per if own else 0)

    @staticmethod
    def _next(r, a, b):
        return a.g.show is b.g.show and b.g.k == a.g.k + 1 or any(
            x.g is a.g and y.g is b.g for x, y in zip(r.units, r.units[1:]))

    def _after(self, r, space):
        for x, y in zip(r.units, r.units[1:]):
            if x.g is space.g and x.g and not y.space:
                return y.gap
        return self.blank(r).after

    def _stand_in(self, r, u):
        """A letter from a font the person agreed to."""
        face, fit = self.font["face"], self.font["fit"]
        gid = face.has_glyph(ord(u.text)) if len(u.text) == 1 else 0
        if not gid:
            return None
        u.fit = fit
        holder = self.font.setdefault("holder", Stand(face, self.font["name"]))
        return holder, gid.to_bytes(2, "big")

    # Lines --------------------------------------------------------------------------------------

    def set(self, r, value):
        piece = self.model.piece[r]
        units = []
        for o in piece.regions:
            o.start = len(units)
            units += self.respell(o, value) if o is r else [self.copy(u) for u in o.units]
        self.fit(piece, units)

    @staticmethod
    def place(units, start):
        x = start
        for k, u in enumerate(units):
            if k:
                x += u.gap
            u.u, x = x, x + u.w
        return x

    @staticmethod
    def extent(units):
        inner = [u for u in units if not u.space]
        return inner[0].u, inner[-1].u + inner[-1].w

    @staticmethod
    def gaps(units):
        """The units that follow a space between two words. Their gap can grow and shrink."""
        first = next(k for k, u in enumerate(units) if not u.space)
        return [b for a, b in zip(units[first:], units[first+1:]) if a.space and not b.space]

    def natural(self, p):
        """Width of a space that has not been stretched."""
        r = p.main
        code = r.show.face.code(" ")
        wide = r.show.face.width(code) / 1000 * r.per if code else 0
        return (wide or .25 * r.em) + r.track

    def fit(self, p, units, flow=True):
        """Place a line as its neighbours are set: to the left, right, middle or both sides."""
        x0, x1 = p.x0, p.x1
        self.place(units, p.units[0].u)
        a, b = self.extent(units)
        mode, spots = self.align(p), self.gaps(units)
        lines, k = self.paragraph(p)
        if mode == "both" and spots:
            extra, space = (x1 - x0 - (b - a)) / len(spots), self.natural(p)
            now = median(p.words) if p.words else space
            # Some programs never set words closer than normal. Then neither does an edit.
            least = .72 if any(o.words and median(o.words) < .97 * self.natural(o) for o in lines or [p]) else \
                .99 if "Skia" in str(self.model.page.parent.metadata.get("producer")) else .84
            if now + extra < least * space or now + extra > max(2.4 * space, 1.3 * now):
                if flow and lines and self.reflow(p, units, lines, k, now + extra < space, x1 - x0):
                    return
                if now + extra < .72 * space:
                    self.squeeze(p, units, b - a - (x1 - x0), space)
                    a, b = self.extent(units)
                    extra = (x1 - x0 - (b - a)) / len(spots)
            for u in spots:
                u.gap += extra
        else:
            lo, hi, why = self.room(p, mode, lines)
            room = dict(right=x1 - lo, middle=2 * min(hi - (x0 + x1) / 2, (x0 + x1) / 2 - lo)).get(mode, hi - x0)
            if b - a > max(room, x1 - x0) + .02:
                if flow and self.reflow(p, units, lines, k, True, hi - x0):
                    return
                rect = self.model.page.rect
                if b - a > abs(p.d[0]) * rect.width + abs(p.d[1]) * rect.height:
                    why = "Text would leave the page."
                self.squeeze(p, units, b - a - room, self.natural(p), why)
        self.place(units, p.units[0].u)
        a, b = self.extent(units)
        shift = dict(right=x1 - b, middle=(x0 + x1 - a - b) / 2).get(mode, x0 - a)
        for u in units:
            u.u += shift
        self.lines[p] = units
        self._refill(p)

    def _refill(self, p):
        """Give dotted leaders beside a line more or fewer dots."""
        a, b = self.extent(self.lines[p])
        for f in self.model.fills:
            em = p.em
            if f.d != p.d or abs(f.v - p.v) > .1 * em or f in self.lines:
                continue
            row = [self.copy(u) for u in f.units]
            dots = [u for u in row if not u.space]
            step = median([y.u - x.u for x, y in zip(dots, dots[1:])])
            right = -.1 * em < f.x0 - p.x1 < 1.5 * em
            if not right and not -.1 * em < p.x0 - f.x1 < 1.5 * em:
                continue
            edge = b + f.x0 - p.x1 if right else a - (p.x0 - f.x1)
            keep = [u for u in dots if (u.u > edge - .3 * step if right else u.u + u.w < edge + .3 * step)]
            if len(keep) < 2:
                raise ValueError("Text would run into the dots beside it.")
            more = keep[0] if right else keep[-1]
            while (more.u - step > edge - .3 * step) if right else (more.u + step + more.w < edge + .3 * step):
                like, more = more, self._moved(more, f.main)
                more.u = like.u - step if right else like.u + step
                keep.insert(0, more) if right else keep.append(more)
            self.lines[f] = keep

    def squeeze(self, p, units, excess, space, why=""):
        """Tighten a line a little, as a typesetter would: word gaps first, then letters."""
        spots = self.gaps(units)
        letters = [b for a, b in zip(units, units[1:]) if not a.space and not b.space]
        give = max(0, sum(min(.2 * space, max(0, u.gap + space * .3)) for u in spots))
        words = min(give, excess)
        tight = (excess - words) / len(letters) if letters else 1e9
        if tight > .016 * p.em:
            wide = (p.x1 - p.x0) / max(1, len(p.units))
            over = max(1, ceil((excess - give - .016 * p.em * len(letters)) / wide))
            raise ValueError(f"{why or 'This text is too long for the line.'} "
                             f"Make it about {over} letter{'s' * (over > 1)} shorter.")
        for u in spots:
            u.gap -= words / len(spots)
        for u in letters:
            u.gap -= tight

    def align(self, p):
        """How a line is set: "left", "right", "middle" or "both"."""
        if hasattr(p, "mode"):
            return p.mode
        m, tol = self.model, max(.35, .03 * p.em)
        mates = sorted((o for o in m.pieces if o is not p and o.d == p.d and abs(o.v - p.v) > .5 * p.em
                        and o.x0 < p.x1 + 2 * p.em and o.x1 > p.x0 - 2 * p.em), key=lambda o: abs(o.v - p.v))
        near = [o for o in mates if abs(o.v - p.v) < 14 * p.em][:8]
        same = lambda a, b: abs(a - b) < tol
        votes, both = dict(left=0., right=0., middle=0.), 0
        for k, o in enumerate(near):
            left, right = same(o.x0, p.x0), same(o.x1, p.x1)
            weight = 1 if k < 4 else .5
            if left and right:
                both += 1
            elif left:
                votes["left"] += weight
            elif right:
                votes["right"] += weight
            elif same(o.x0 + o.x1, p.x0 + p.x1):
                votes["middle"] += weight
        edges = [o.x1 for o in m.pieces if o is not p and o.d == p.d and o.x1 - o.x0 > 8 * p.em]
        space, own = self.natural(p), median(p.words) if p.words else 0
        stretched = own and abs(own - space) > .02 * p.em
        uneven = own and any(o.words and same(o.x0, p.x0) and same(o.x1, p.x1) and
                             abs(median(o.words) - own) > .015 * p.em for o in near)
        frame = self._frame(p)
        if own and p.x1 - p.x0 > 8 * p.em and ((both and (uneven or stretched)) or
                                               stretched and any(same(e, p.x1) for e in edges)):
            p.mode = "both"
        elif max(votes.values()) and list(votes.values()).count(max(votes.values())) == 1:
            p.mode = max(votes, key=votes.get)
        elif votes["left"]:
            p.mode = "left"
        else:
            p.mode = self._framed(p, frame, tol)
        return p.mode

    def _frame(self, p):
        """The cell or panel around a line, as its left and right edge."""
        if p.d != (1, 0):
            return None
        found = [(s.box[0], s.box[2]) for s in self.model.shapes
                 if s.box[0] < p.x0 and s.box[2] > p.x1 and s.box[1] < p.v - .5 * p.em and s.box[3] > p.v
                 and s.kind == "line" and s not in [d for d, _ in self.model.decor(p)]]
        rules = [(s.box[0], s.box[2]) for s in self.model.shapes if s.kind == "line" and
                 s.box[0] < p.x0 + .1 and s.box[2] > p.x1 - .1 and s.box[3] - s.box[1] < 2 and
                 0 <= s.box[1] - p.v < 2.5 * p.em and s not in [d for d, _ in self.model.decor(p)]]
        return min(found + rules, key=lambda f: f[1] - f[0], default=None)

    def _framed(self, p, frame, tol):
        others = [o for o in self.model.pieces if o is not p and o.d == p.d]
        frames = [frame] if frame else []
        if p.d == (1, 0):
            frames.append((0, self.model.page.rect.width))
            if others:
                frames.append((min(o.x0 for o in others), max(o.x1 for o in others)))
        for a, b in frames:
            left, right = p.x0 - a, b - p.x1
            if abs(left - right) < 2 * tol and left > .8 * p.em:
                return "middle"
        if frame and -tol < frame[1] - p.x1 < 1.2 * p.em and p.x0 - frame[0] > frame[1] - p.x1 + 1.5 * p.em:
            return "right"
        if p.d == (1, 0) and others:           # Set against the right margin on its own
            left = min(o.x0 for o in others)
            rights = [o.x1 for o in others] + [self.model.page.rect.width - left] + [
                s.box[2] for s in self.model.shapes if s.kind == "line" and s.box[2] - s.box[0] > 12 * p.em]
            if any(abs(e - p.x1) < tol for e in rights) and p.x0 > left + 1.5 * p.em and \
                    not any(abs(o.x0 - p.x0) < tol for o in others):
                return "right"
        return "left"

    def room(self, p, mode, lines):
        """How far a line may reach to both sides, and what stops it."""
        m, page = self.model, self.model.page.rect
        flat, em = p.d == (1, 0), p.em
        corners = [x*p.d[0] + y*p.d[1] for x in (0, page.width) for y in (0, page.height)]
        lo, hi, why = min(corners), max(corners), "Text would leave the page."
        if not flat and p.d not in ((-1, 0), (0, 1), (0, -1)):
            return lo, hi, why
        margin = min([o.x0 for o in m.pieces if o.d == p.d], default=p.x0) - lo
        far = max([o.x1 for o in m.pieces if o.d == p.d], default=p.x1)
        if margin > 0:                         # Keep the page's own margin on the other side
            keep = min(margin, .12 * (hi - lo))
            sure = sum(abs(o.x1 - far) < .1 * em for o in m.pieces if o is not p and o.d == p.d) > 1
            hi = max(far, hi - max(.5 * em, keep if sure else keep / 2))
            lo = lo + max(.5 * em, keep)

        def stop(x, right, pad, reason):
            nonlocal lo, hi, why
            if right and x - pad < hi and x >= p.x1 - .1 * em:
                hi, why = max(p.x1, x - pad), reason
            elif not right and x + pad > lo and x <= p.x0 + .1 * em:
                lo, why = min(p.x0, x + pad), reason if mode != "left" else why
        beside = "Text would overlap the text beside it."
        for o in m.pieces:
            if o is p or o.d != p.d or abs(o.v - p.v) > .9 * max(em, o.em):
                continue
            stop(o.x0, True, min(o.x0 - p.x1, .5 * em) if o.x0 >= p.x1 else 0, beside)
            stop(o.x1, False, min(p.x0 - o.x1, .5 * em) if o.x1 <= p.x0 else 0, beside)
        decor = [s for s, _ in m.decor(p)]
        for s in m.shapes:
            if s in decor:
                continue
            a, b, top, foot = m.span(s, p)
            if foot - top < .5 * em or top > -.15 * em or foot < -.6 * em:
                continue
            solid = s.kind != "path"
            inside = a < p.x0 + .1 * em and b > p.x1 - .1 * em
            if inside and not solid:
                continue
            reason = "Text would run over the drawing beside it." if not inside else "Text would leave its box."
            pad = min(.35 * em, max(0, (p.x0 - a) if inside else .35 * em))
            for x in (a, b):
                stop(x, True, min(pad, max(0, x - p.x1)), reason)
                stop(x, False, min(pad, max(0, p.x0 - x)), reason)
        if flat:
            a, _, b, _ = self.frame_of(p)
            for x in (a, b):
                stop(x, True, 0, "Text would be cut off by its frame.")
                stop(x, False, 0, "Text would be cut off by its frame.")
        if lines:
            edge = self.measure_of(lines)
            if edge < hi and mode == "left":
                hi, why = max(edge, p.x1), "This line is full."
        return lo, hi, why

    def frame_of(self, p):
        """The visible part of the page around a line. A frame made for this line alone can grow."""
        s, m = p.main.show, self.model
        f = s.frame
        if f is None or any(t.frame is f and t.glyphs and not {g.show for r in p.regions for g in r.glyphs} >= {t}
                            and any(g.text.strip() for g in t.glyphs) for t in m.shows) or \
                any(o.frame is f and o not in [d for d, _ in m.decor(p)] for o in m.shapes):
            return s.clip
        return f["outer"]

    # Paragraphs -----------------------------------------------------------------------------------

    def paragraph(self, p):
        """The wrapped lines around a line and its place among them, or nothing."""
        if len(p.main.text) < 8:
            return [], 0
        m = self.model
        kin = [o for o in m.pieces if o.d == p.d and abs(o.em - p.em) < .03 * p.em and
               o.x0 < p.x1 and o.x1 > p.x0 and
               min(abs(o.x0 - p.x0) - 4 * p.em, abs(o.x1 - p.x1), abs(o.x0 + o.x1 - p.x0 - p.x1)) < .1 * p.em]
        kin.sort(key=lambda o: o.v)
        k = kin.index(p)
        block = [p]
        for step in (-1, 1):
            j, lead = k + step, None
            while 0 <= j < len(kin):
                a, b = (kin[j], block[0]) if step < 0 else (block[-1], kin[j])
                gap = b.v - a.v
                if lead is None and len(block) > 1:
                    lead = block[1].v - block[0].v
                if not .9 * p.em < gap < 2.2 * p.em or lead and abs(gap - lead) > .08 * lead:
                    break
                block.insert(0, kin[j]) if step < 0 else block.append(kin[j])
                j += step
        if len(block) < 2:
            return [], 0
        starts = [o.regions[0].text[0] for o in block[1:]]
        full = sum(self.align(o) == "both" for o in block) * 2 >= len(block) and len(block) > 1
        if not full and sum(c.islower() for c in starts) < .4 * len(starts) or max(o.x1 - o.x0 for o in block) < 12 * p.em:
            return [], 0
        edge = max(o.x1 for o in block)
        wide = max(o.x1 - o.x0 for o in block)
        ragged = self.align(p) in ("right", "middle")
        parts, tol = [[block[0]]], .1 * p.em
        for a, b in zip(block, block[1:]):
            ends = a.regions[-1].text[-1] in ".!?:" and not b.regions[0].text[0].islower()
            free = wide - a.x1 + a.x0 if ragged else edge - a.x1
            fits = self.natural(a) + self.first(b) < free - tol
            if fits and not full and b.regions[0].text[0].islower():
                return [], 0                   # Lines that were broken by hand, not wrapped
            if fits or ends and a.x1 < edge - 2 * p.em:
                parts.append([])               # The next word would have fitted, so this line ended
            parts[-1].append(b)
        part = next(q for q in parts if p in q)
        return (part, part.index(p)) if len(part) > 1 else ([], 0)

    @staticmethod
    def first(p):
        """Width of a line's first word."""
        inner = [u for u in p.units]
        k = next(k for k, u in enumerate(inner) if not u.space)
        end = next((j for j in range(k, len(inner)) if inner[j].space), len(inner)) - 1
        return inner[end].u + inner[end].w - inner[k].u

    def measure_of(self, lines):
        """The right edge a wrapped paragraph was set to, as far as its line breaks tell."""
        low = max(o.x1 for o in lines)
        high = min((a.x1 + self.natural(a) + self.first(b) for a, b in zip(lines, lines[1:])), default=low)
        if high <= low:
            return low
        page = self.model.page.rect
        left = min(o.x0 for o in lines)
        marks = [page.width - left] + [e for s in self.model.shapes if s.kind != "path"
                                       for e in (s.box[2],) if s.box[2] - s.box[0] > .6 * (low - left)]
        marks += [o.x1 for o in self.model.pieces if abs(o.x0 - left) < .5]
        fits = [e for e in marks if low - .1 <= e <= high]
        return min(fits, default=high - .02 * (high - low)) if lines[0].d == (1, 0) else low

    def reflow(self, p, units, lines, k, long, width):
        """Move words to the next line, or up from it, until the paragraph sits right again."""
        if not lines or k == len(lines) - 1:
            return False
        mode = self.align(p)
        if mode in ("right", "middle"):
            width = max(o.x1 - o.x0 for o in lines)
        elif mode == "left":
            width = self.measure_of(lines) - p.x0
        rows = [units] + [[self.copy(u) for u in o.units] for o in lines[k+1:]]
        rest = lines[k:]
        plans = []

        def wide(j):
            self.place(rows[j], 0)
            a, b = self.extent(rows[j])
            return b - a - sum(max(0, u.gap + self._before(rows[j], u) - self.natural(rest[j])) for u in self.gaps(rows[j]))

        def seam(a, b):
            """Whether words can pass between two lines: same style, no word divided."""
            return a.look.look == b.look.look and a.text[-1] not in "-\u2010\xad"
        for j in range(len(rest)):
            room = rest[j].x1 - rest[j].x0 if self.align(rest[j]) == "both" else \
                width + rest[0].x0 - rest[j].x0
            if mode in ("right", "middle"):
                room = width
            if self.align(rest[j]) != "both" and mode == "both":
                room = p.x1 - rest[j].x0       # The last line of a justified paragraph
            moved = False
            while wide(j) > room + .02:
                if j == len(rest) - 1:
                    return False               # A new line would be needed
                row = rows[j]
                cut = max((i for i, u in enumerate(row) if u.space and any(not v.space for v in row[i:])
                           and any(not v.space for v in row[:i])), default=None)
                if cut is None or not seam(next(u for u in reversed(row) if not u.space),
                                           next(u for u in rows[j+1] if not u.space)):
                    return False
                word = [u for u in row[cut+1:] if not u.space]
                rows[j] = row[:cut] + ([row[cut]] if row[cut].code else [])
                self._join(rows, j + 1, word, rest[j+1])
                moved = True
            if not long and self.align(rest[j]) == "both" and j < len(rest) - 1:
                while True:                    # Fill a line that became too empty
                    row, after = rows[j], rows[j+1]
                    i = next(i for i, u in enumerate(after) if not u.space)
                    end = next((e for e in range(i, len(after)) if after[e].space), None)
                    if end is None or not seam(next(u for u in reversed(row) if not u.space), after[i]):
                        break
                    word = after[i:end]
                    size = sum(u.w for u in word) + sum(u.gap for u in word[1:])
                    if wide(j) + self.natural(rest[j]) + size > room:
                        break
                    r = rest[j].regions[-1]
                    while row and row[-1].space:
                        row.pop()
                    space = self.blank(r)
                    fresh = [self._moved(u, r) for u in word]
                    fresh[0].gap = space.after
                    row += [space] + fresh
                    first = after[i].gap
                    del after[i:end+1]
                    after[i].gap = first
                    moved = True
            plans.append((rest[j], rows[j]))
            if not moved and j:
                break
        for o, row in plans:
            last = o is lines[-1]
            for r in o.regions:
                r.hunks = getattr(r, "hunks", None) or []
            self.lines[o] = row
            self.place(row, o.units[0].u)
            a, b = self.extent(row)
            spots = self.gaps(row)
            if self.align(o) == "both" and not last and spots:
                extra = (o.x1 - o.x0 - (b - a)) / len(spots)
                for u in spots:
                    u.gap += extra
            self.place(row, o.units[0].u)
            a, b = self.extent(row)
            shift = dict(right=o.x1 - b, middle=(o.x0 + o.x1 - a - b) / 2).get(mode, o.x0 - a)
            for u in row:
                u.u += shift
        return True

    @staticmethod
    def _before(row, u):
        k = row.index(u)
        return row[k-1].w + (row[k-1].gap or 0) if k else 0

    @staticmethod
    def _moved(u, r):
        c = Edit.copy(u)
        c.g, c.look = None, r
        return c

    def _join(self, rows, j, word, p):
        r = p.regions[0]
        row = rows[j]
        k = next(i for i, u in enumerate(row) if not u.space)
        fresh, space = [self._moved(u, r) for u in word], self.blank(r)
        fresh[0].gap = row[k].gap
        row[k].gap = space.after
        rows[j] = row[:k] + fresh + [space] + row[k:]

    # What follows the text ----------------------------------------------------------------------

    def ends(self, p, a, b):
        """Where a shape from `a` to `b` along a line belongs after the change."""
        old, new = p.units, self.lines[p]
        inside = [k for k, u in enumerate(old) if not u.space and a - .05 * p.em <= u.u + u.w / 2 <= b + .05 * p.em]
        i, j = inside[0], inside[-1]
        kept = {id(u.g): k for k, u in enumerate(new) if u.g}
        inner = [k for k, u in enumerate(old) if not u.space]
        solid = [k for k, u in enumerate(new) if not u.space]
        if i == inner[0]:
            start = solid[0]
        elif old[i].g and id(old[i].g) in kept:
            start = kept[id(old[i].g)]
        else:                                  # Its first letter was replaced: go by the one before
            before = next((kept[id(old[k].g)] for k in range(i - 1, -1, -1) if old[k].g and id(old[k].g) in kept), -1)
            start = next((k for k in solid if k > before), solid[-1])
        if j == inner[-1]:
            end = solid[-1]
        elif old[j].g and id(old[j].g) in kept:
            end = kept[id(old[j].g)]
        else:
            after = next((kept[id(old[k].g)] for k in range(j + 1, len(old)) if old[k].g and id(old[k].g) in kept), len(new))
            end = next((k for k in reversed(solid) if k < after), solid[0])
        if end < start:
            return None
        return (new[start].u + a - old[i].u, new[end].u + new[end].w + b - old[j].u - old[j].w)


class Stand:
    """A whole font file that stands in for letters the PDF does not have."""
    step, kind, ok, base, ref = 2, "Type0", True, "", None

    def __init__(self, face, name):
        self.face, self.name, self.family, self.seen, self.offered = face, name, name, {}, {}

    def width(self, code):
        return self._widths().get(code, 0)

    def _widths(self):
        if not hasattr(self, "wide"):
            self.wide = {self.face.has_glyph(c).to_bytes(2, "big"): self.face.glyph_advance(c) * 1000
                         for c in self.face.valid_codepoints()}
        return self.wide


# Writing ---------------------------------------------------------------------------------------------

def number(v):
    return FloatObject(f"{v:.5f}".rstrip("0").rstrip(".") if abs(v) >= 5e-6 else "0")


class Writer:
    """Puts an edit into a copy of the file."""

    def __init__(self, data, edit):
        self.data, self.edit, self.model = data, edit, edit.model
        self.doc = pdf.open(stream=data, filetype="pdf")
        self.n = self.model.page.number
        self.swap = {}                         # (stream, index) to the instructions to put there
        self.grown = {}                        # Forms whose frame grows, with their new extent
        self.names = {}                        # (stream, font) to a resource name
        self.new_names = {}                    # Stream to {category: {name: object}}
        self.expected = {}                     # Show to its glyphs after the edit
        self.boxes = []

    def run(self):
        edit, model = self.edit, self.model
        moved, gone, follow, before = {}, set(), {}, {}
        for piece, units in list(edit.lines.items()):
            self._collect(piece.units, units, moved, gone, follow, before, 0)
            for r in piece.regions:
                for twin in model.twins.get(r, ()):
                    mine = [u for u in units if u.look is r]
                    link = {id(a.g): b for a, b in zip(r.units, twin.units) if a.g and b.g}
                    copies = []
                    for u in mine:
                        c = Edit.copy(u)
                        c.u += twin.x0 - r.x0
                        if u.g:
                            c.g = link[id(u.g)].g
                        copies.append(c)
                    self._collect(twin.units, copies, moved, gone, follow, before, 0)
        shows = {g.show for g in (*moved, *follow, *before)} | {g.show for g in gone}
        for s in sorted(shows, key=lambda s: s.raw):
            self._show(s, moved, gone, follow, before)
        self._shapes()
        self._frames()
        self._streams()
        self._notes()
        return self.doc.tobytes(garbage=1, deflate=True)

    def _collect(self, old, new, moved, gone, follow, before, _):
        kept, last, waiting = set(), None, []
        for u in new:
            if u.g:
                kept.add(u.g)
                if abs(u.u - u.g.u) > 1e-4:
                    moved[u.g] = u.u
                if waiting:
                    before[u.g], waiting = waiting, []
                last = u.g
            elif u.code is None:
                continue                       # A gap that reads as a space
            elif last:
                follow.setdefault(last, []).append(u)
            else:
                waiting.append(u)
        lost = [u.g for u in old if u.g and u.g not in kept]
        gone.update(lost)
        if waiting:                            # Nothing of the line is left
            before[lost[0]] = waiting

    def _show(self, s, moved, gone, follow, before):
        """Write one text instruction with its glyphs at their new places."""
        out, items = [], []                    # Instructions so far, and the array being filled
        now = [s.face, (1, 1, 0)]
        pen, state = s.start, s.state
        raw, seq = b"", []

        def flush():
            nonlocal raw, items
            if raw:
                items.append(ByteStringObject(raw))
                raw = b""
            if items:
                out.append(([ArrayObject(items)], b"TJ"))
                items = []

        def use(face, fit):
            if now[0] is face and now[1] == fit:
                return
            flush()
            if now[0] is not face or now[1][0] != fit[0]:
                out.append(([NameObject("/" + self._name(s.path, face, s)), number(s.tfs * fit[0])], b"Tf"))
            if now[1][1] != fit[1]:
                out.append(([number(s.th * fit[1] * 100)], b"Tz"))
            if now[1][2] != fit[2]:
                out.extend(self._stroke(s, fit[2]))
            now[:] = face, fit

        def advance(target):
            nonlocal pen, raw
            per = s.per * now[1][0] * now[1][1]
            step = -(target - pen) / per * 1000 if per else 0
            if abs(step) > .02:
                if raw:
                    items.append(ByteStringObject(raw))
                    raw = b""
                items.append(number(step))
                pen = target

        def draw(face, code, w, target, fit, text, g=None):
            nonlocal pen, raw
            use(face, fit)
            advance(target)
            raw += code
            seq.append((g, text, target, face, fit))
            pen += w + (s.tc + (s.tw if code == b" " else 0)) * s.along * fit[1]
        for g in s.glyphs:
            for u in before.get(g, ()):
                draw(u.face, u.code, u.w, u.u, u.fit, u.text)
            if g not in gone:
                draw(s.face, g.code, g.w, moved.get(g, g.u), (1, 1, 0), g.text, g)
            for u in follow.get(g, ()):
                draw(u.face, u.code, u.w, u.u, u.fit, u.text)
        use(s.face, (1, 1, 0))
        if s.chained:
            advance(s.end)
        flush()
        args, op = self.model.streams[s.path]["ops"][s.op]
        lead = [([args[0]], b"Tw"), ([args[1]], b"Tc")] if op == b'"' else []
        if op in (b"'", b'"'):
            lead.append(([], b"T*"))
        self.swap[s.path, s.op] = lead + out
        self.expected[s] = seq
        changed = any(g in gone or g in before or g in follow for g in s.glyphs)
        for i in s.marks if changed else ():
            self._unmark(s.path, i)

    def _unmark(self, path, i):
        """Drop the spelled-out copy of the old words that some files keep beside the glyphs."""
        if i is None:
            return
        stream = self.model.streams[path]
        args, op = stream["ops"][i]
        about = args[1] if isinstance(args[1], dict) else entry(entry(stream["resources"], "/Properties"), args[1])
        if about and "/ActualText" in about:
            rest = DictionaryObject({k: v for k, v in about.items() if k != "/ActualText"})
            self.swap[path, i] = [([args[0], rest], op)]

    def unseen(self, s, rows):
        """Instructions for invisible text of its own, given inside those of another text."""
        out = [([], b"ET"), ([], b"q"), ([], b"BT"), ([number(3)], b"Tr")]
        out += [([number(0)], op) for op in (b"Tc", b"Tw", b"Ts")]
        back = tuple(~pdf.Matrix(*s.state["ctm"]))
        for outline, text, file in rows:
            left, right, top = (pdf.Point(outline[k]) for k in (3, 2, 0))
            wide, tall = abs(right - left), abs(top - left)
            stand = Stand(pdf.Font(fontbuffer=file) if file else pdf.Font("helv"), "GH" + (sha1(file).hexdigest()[:8] if file else "elv"))
            codes = [stand.face.has_glyph(ord(c)).to_bytes(2, "big") for c in text] if file else \
                [c.encode("cp1252", "replace") for c in text]
            size = tall * .8
            natural = stand.face.text_length(text, size)
            if min(wide, tall, natural) < .1:
                continue
            if (s.path, stand.name) not in self.names:
                page = self.doc[self.n]
                ref = page.insert_font(fontname=stand.name, fontbuffer=file) if file else page.insert_font(fontname="helv")
                self.names[s.path, stand.name] = ref
                self.new_names.setdefault(s.path, {}).setdefault("Font", {})[stand.name] = ref
            across, base = (right - left) / wide, left + (top - left) * .22
            up = (top - left) / tall
            m = mul((across.x, across.y, up.x, up.y, base.x, base.y), back)
            out += [([NameObject("/" + stand.name), number(size)], b"Tf"), ([number(wide / natural * 100)], b"Tz"),
                    ([number(v) for v in m], b"Tm"), ([ByteStringObject(b"".join(codes))], b"Tj")]
        return out + [([], b"ET"), ([], b"Q"), ([], b"BT")]

    def _stroke(self, s, width):
        """Make letters heavier with an outline in their own colour, or stop doing so."""
        if not width:
            args, op = s.state["stroke"]
            back = [s.state["strokes"]] if s.state["strokes"] else []
            return [([number(s.tr)], b"Tr"), ([number(s.state["lw"])], b"w")] + back + ([(args, op)] if args else [([number(0)], b"G")])
        args, op = s.state["fill"]
        paint = [(s.state["fills"][0], b"CS")] if s.state["fills"] else []
        paint.append((args, COLOURS[op]) if args else ([number(0)], b"G"))
        return paint + [([number(width * s.text_scale)], b"w"), ([number(2)], b"Tr")]

    def _name(self, path, face, s):
        """What a font is called in one stream. Fonts from elsewhere are added to it."""
        if (path, face) in self.names:
            return self.names[path, face]
        fonts = entry(self.model.streams[path]["resources"], "/Font") or {}
        name = None
        for key in fonts:
            ref = getattr(fonts.raw_get(key), "idnum", None) if hasattr(fonts, "raw_get") else None
            if face.ref is not None and ref == face.ref or face.ref is None and key[1:] == face.name:
                name = key[1:]
                break
        if name is None:
            if isinstance(face, Stand):
                page = self.doc[self.n]
                turn = page.rotation
                face.ref = page.insert_font(fontname=face.name, fontbuffer=self.edit.font["file"])
                page.set_rotation(turn)
                name = face.name
            else:
                name = f"GF{face.ref}"
            require(face.ref, "The font could not be added.")
            self.new_names.setdefault(path, {}).setdefault("Font", {})[name] = face.ref
        self.names[path, face] = name
        return name

    def _shapes(self):
        """Lines, marks and boxes that belong to the text get its new width."""
        for p in self.edit.lines:
            for s, _ in self.model.decor(p):
                a, b, *_ = self.model.span(s, p)
                ends = self.edit.ends(p, a, b)
                self._mark(s.box, 1)
                if ends is None:
                    self._drop(s)
                    continue
                da, db = ends[0] - a, ends[1] - b
                if max(abs(da), abs(db)) < 1e-3:
                    continue
                self._move(s, p, lambda u: da if u - a < b - u else db)
            self._holes(p)
            self._leaders(p)
            self._dots(p)

    def _drop(self, s):
        """Stop drawing a shape. Returns whether it stands alone in its instructions."""
        ops = self.model.streams[s.path]["ops"]
        first = s.ops[0][0]
        if not all(ops[k][1] in (b"re", b"m", b"l", b"c", b"h") for k in range(first, s.op)) or \
                sum(ops[k][1] in (b"re", b"m") for k in range(first, s.op)) > 1 or ops[first-1][1] in (b"re", b"l", b"c", b"h"):
            return False
        for k in range(first, s.op + 1):
            self.swap[s.path, k] = []
        return True

    def _dots(self, p):
        a, b = self.edit.extent(self.edit.lines[p])
        for row, right in self.model.dotted(p):
            step, first = abs(row[1][0] - row[0][0]), row[0]
            edge = b + first[0] - p.x1 if right else a - (p.x0 - first[1])
            for x0, x1, s in row:
                self._mark(s.box, 1)
                if (x0 < edge - .3 * step) if right else (x1 > edge + .3 * step):
                    require(self._drop(s), "Text would overlap nearby content.")
            s, more = first[2], []
            count = floor((first[0] - edge if right else edge - first[1]) / step + .3)
            ops = self.model.streams[s.path]["ops"]
            for k in range(1, count + 1):      # The same dot again, one step further each time
                if s.ops[0][1] != "re" or not self._drop(s):
                    break
                self._move(s, p, lambda u: -k * step if right else k * step)
                more += self.swap.pop((s.path, s.ops[0][0])) + [ops[s.op]]
            if more:
                self.swap[s.path, s.ops[0][0]] = more + [ops[s.ops[0][0]]]
                self.swap[s.path, s.op] = [ops[s.op]]

    def _leaders(self, p):
        """A dotted or plain rule that runs from the text to something else keeps its distance."""
        a, b = self.edit.extent(self.edit.lines[p])
        for s in self.model.leaders(p):
            x0, x1, *_ = self.model.span(s, p)
            left, right = (b - p.x1, 0) if x0 >= p.x1 - .1 * p.em else (0, a - p.x0)
            if abs(left) + abs(right) > 1e-3 and x0 + left < x1 + right:
                self._mark(s.box, 1)
                self._move(s, p, lambda u: left if u - x0 < x1 - u else right)

    def _move(self, s, p, step):
        """Shift the points of a path along the line. `step` gives the shift at a position."""
        points = []
        for x, y in s.points:
            k = step(x*p.d[0] + y*p.d[1])
            points.append((x + k*p.d[0], y + k*p.d[1]))
        self._mark(hull(points), 1)
        back = tuple(~pdf.Matrix(*s.ctm))
        points = [at(back, *q) for q in points]
        if s.ops[0][1] == "re":
            (x, y), (x1, y1) = points[0], points[2]
            self.swap[s.path, s.ops[0][0]] = [([number(v) for v in (x, y, x1 - x, y1 - y)], b"re")]
            return
        changed = {}
        for (i, k), q in zip(s.ops, points):
            changed.setdefault(i, {})[k] = q
        for i, places in changed.items():
            args, op = self.model.streams[s.path]["ops"][i]
            args = list(args)
            for k, q in places.items():
                args[2*k:2*k+2] = [number(q[0]), number(q[1])]
            self.swap[s.path, i] = [(args, op)]

    def _holes(self, p):
        """Breaks in an underline go where the letters went that hang below it."""
        new = {id(u.g): u for u in self.edit.lines[p] if u.g}
        for s in self.model.holes:
            a, b, top, foot = self.model.span(s, p)
            if b - a > 1.5 * p.em or top < -.3 * p.em or foot > 1.2 * p.em or b < p.x0 or a > p.x1:
                continue
            under = min((u for u in p.units if u.g and not u.space), key=lambda u: abs(u.u + u.w / 2 - (a + b) / 2))
            to = new.get(id(under.g))
            if to is None:                     # Its letter is gone: an empty break
                self._move(s, p, lambda u: (a + b) / 2 - u)
            elif abs(to.u - under.u) > 1e-3:
                self._move(s, p, lambda u: to.u - under.u)

    def _frames(self):
        """Widen a clipping frame that was made to fit the old words."""
        for p, units in self.edit.lines.items():
            s = p.main.show
            a, b = self.edit.extent(units)
            if p.d != (1, 0) or s.frame is None or a > s.clip[0] - .01 and b < s.clip[2] + .01 or \
                    self.edit.frame_of(p) is s.clip:
                continue
            f = s.frame
            back = tuple(~pdf.Matrix(*f["ctm"]))
            new = [at(back, x, y) for x in (a - .1 * p.em, b + .1 * p.em) for y in (s.clip[1], s.clip[3])]
            if f["op"] is None:
                self.grown[f["path"]] = hull(new)
                continue
            args, op = self.model.streams[f["path"]]["ops"][f["op"]]
            x, y, w, h = (float(v) for v in args)
            x0, y0, x1, y1 = hull(new + [(x, y), (x + w, y + h)])
            self.swap[f["path"], f["op"]] = [([number(v) for v in (x0, y0, x1 - x0, y1 - y0)], op)]

    def _mark(self, box, pad):
        self.boxes.append(pdf.Rect(box) + (-pad, -pad, pad, pad))

    def _notes(self):
        """Links and marker annotations follow their words."""
        page = self.doc[self.n]
        turn = page.rotation
        page.set_rotation(0)
        to_page = tuple(page.transformation_matrix)
        back = tuple(~pdf.Matrix(*to_page))
        renew = set()
        for ref, kind, _ in page.annot_xrefs():
            if not ref or kind not in (pdf.PDF_ANNOT_LINK, pdf.PDF_ANNOT_HIGHLIGHT, pdf.PDF_ANNOT_UNDERLINE,
                                       pdf.PDF_ANNOT_STRIKE_OUT, pdf.PDF_ANNOT_SQUIGGLY):
                continue
            for key, size in (("Rect", 4), ("QuadPoints", 8)):
                what, text = self.doc.xref_get_key(ref, key)
                if what != "array":
                    continue
                values = [float(v) for v in text.strip("[] ").split()]
                for k in range(0, len(values) - size + 1, size):
                    points = [at(to_page, *values[j:j+2]) for j in range(k, k + size, 2)]
                    new = self._follow(points)
                    if new:
                        values[k:k+size] = [round(v, 3) for q in new for v in at(back, *q)]
                        renew.add((ref, kind))
                self.doc.xref_set_key(ref, key, "[" + " ".join(f"{v:g}" if abs(v) < 1e5 else str(v) for v in values) + "]") \
                    if (ref, kind) in renew else None
        for ref, kind in renew:
            if kind != pdf.PDF_ANNOT_LINK:
                self.doc.xref_set_key(ref, "AP", "null")
                page = self.doc.reload_page(page)
                note = page.load_annot(ref)
                self._mark(note.rect, 3)
                note.update()
        page.set_rotation(turn)

    def _follow(self, points):
        for p in self.edit.lines:
            us = [x*p.d[0] + y*p.d[1] for x, y in points]
            vs = [x*p.n[0] + y*p.n[1] - p.v for x, y in points]
            a, b = min(us), max(us)
            if min(vs) > -.3 * p.em or max(vs) < -.1 * p.em or max(vs) - min(vs) > 2.6 * p.em:
                continue
            if not self.model.snaps(p, a, b, .45):
                continue
            ends = self.edit.ends(p, a, b)
            self._mark(hull(points), 2)
            if ends:
                points = [(x + (ends[0] - a if u - a < b - u else ends[1] - b) * p.d[0],
                           y + (ends[0] - a if u - a < b - u else ends[1] - b) * p.d[1])
                          for (x, y), u in zip(points, us)]
                self._mark(hull(points), 2)
                return points
        return None

    # Streams --------------------------------------------------------------------------------------

    def _streams(self):
        """Write new copies of the changed streams. Other pages keep the originals."""
        touched = {path for path, _ in self.swap}
        touched |= {path[:k] for path in touched for k in range(len(path))}
        for path in sorted(touched, key=lambda t: (-len(t), t)):
            stream = self.model.streams[path]
            ops = []
            for i, one in enumerate(stream["ops"]):
                ops += self.swap.get((path, i), [one])
            changed = ContentStream(None, None)
            changed.operations = ops
            body, more = changed.get_data(), self.new_names.get(path, {})
            if not path:
                ref = self.doc.get_new_xref()
                self.doc.update_object(ref, "<<>>")
                self.doc.update_stream(ref, body)
                page = self.doc[self.n].xref
                self.doc.xref_set_key(page, "Contents", f"{ref} 0 R")
                if more:
                    self._extend(page, more, ops, self._above(page))
                continue
            args, op = self.model.streams[path[:-1]]["ops"][path[-1]]
            forms = entry(self.model.streams[path[:-1]]["resources"], "/XObject")
            old = forms.raw_get(args[0]).idnum
            ref = self.doc.get_new_xref()
            self.doc.update_object(ref, self.doc.xref_object(old, compressed=True))
            for key in ("Filter", "DecodeParms", "Length"):
                self.doc.xref_set_key(ref, key, "null")
            self.doc.update_stream(ref, body, new=True)
            if path in self.grown:
                kind, text = self.doc.xref_get_key(ref, "BBox")
                old_box = [float(v) for v in text.strip("[]").split()]
                box = hull([self.grown[path][:2], self.grown[path][2:], old_box[:2], old_box[2:]])
                self.doc.xref_set_key(ref, "BBox", "[" + " ".join(f"{v:.3f}" for v in box) + "]")
            if more:
                parent = self.doc.xref_get_key(ref, "Resources")[0] == "null"
                self._extend(ref, more, ops, self._above(self.doc[self.n].xref) if parent else None)
            name = f"GX{ref}"
            self.swap[path[:-1], path[-1]] = [([NameObject("/" + name)], op)]
            self.new_names.setdefault(path[:-1], {}).setdefault("XObject", {})[name] = ref

    def _above(self, ref):
        """Resources a page inherits, as text, when it has none of its own."""
        node = ref
        for _ in range(64):
            kind, text = self.doc.xref_get_key(node, "Resources")
            if kind != "null":
                return None if node == ref else text
            kind, text = self.doc.xref_get_key(node, "Parent")
            if kind != "xref":
                return None
            node = int(text.split()[0])
        return None

    def _extend(self, ref, more, ops, inherited):
        """Add names to a private copy of the resources, and forget copied forms."""
        doc = self.doc

        def own(key, default):
            kind, text = doc.xref_get_key(ref, key)
            if kind == "xref":
                doc.xref_set_key(ref, key, doc.xref_object(int(text.split()[0]), compressed=True))
            elif kind == "null":
                doc.xref_set_key(ref, key, default)
        if inherited and inherited.endswith(" R"):
            inherited = doc.xref_object(int(inherited.split()[0]), compressed=True)
        own("Resources", inherited or "<<>>")
        used = {str(a[0]) for a, op in ops if op == b"Do"}
        for category, names in more.items():
            own("Resources/" + category, "<<>>")
            for name, target in names.items():
                doc.xref_set_key(ref, f"Resources/{category}/{name}", f"{target} 0 R")
        if "XObject" in more:
            was = {str(self.model.streams[p]["ops"][i][0][0]) for (p, i) in self.swap
                   if i < len(self.model.streams[p]["ops"]) and self.model.streams[p]["ops"][i][1] == b"Do"}
            for name in was - used:
                if doc.xref_get_key(ref, f"Resources/XObject{name}")[0] != "null":
                    doc.xref_set_key(ref, f"Resources/XObject{name}", "null")


# Editing ---------------------------------------------------------------------------------------------

def index(data, page):
    """Returns (what is on the page, editable spans, fonts, glyphs in the order they are painted)."""
    require(not page.rotation, "Set the page rotation to zero before indexing.")
    require(page.parent.get_sigflags() <= 0 and not any(
        w.field_type == pdf.PDF_WIDGET_TYPE_SIGNATURE for w in page.widgets()),
        "Signature fields detected. Editing disabled.")
    model = Model(data, page)
    spans = []
    for r in model.regions:
        if r.text in (LABEL, COPY_LABEL) or r.box.is_empty or not page.rect.contains(r.box):
            continue
        base = r.show.face.base or r.show.face.family
        spans.append(dict(id=min(g.show.first + g.k for g in r.glyphs), text=r.text, box=list(r.box), font=base,
                          size=round(r.em, 2), region=r))
    return model, spans, model.faces, model.trace


def preview_scale(page):
    """Use 144 dpi, reduced on large pages so no side exceeds 4400 pixels."""
    return min(2, 4400 / max(page.rect.width, page.rect.height))


def render(page):
    scale = preview_scale(page)
    pix = page.get_pixmap(matrix=pdf.Matrix(scale, scale))
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def shaped(text):
    """Whether letters change their form with their neighbours, which needs more than a font."""
    return any("\u0590" <= c <= "\u109f" or "\u1780" <= c <= "\u17ff" or "\ufb1d" <= c <= "\ufeff" for c in text)


def drawn(data, face, code):
    """Try a code on an empty page."""
    doc = pdf.open(stream=data, filetype="pdf")
    page = doc.new_page(width=200, height=200)
    ref = doc.get_new_xref()
    doc.update_object(ref, "<<>>")
    doc.update_stream(ref, b"BT /F 80 Tf 60 80 Td <" + code.hex().encode() + b"> Tj ET")
    doc.xref_set_key(page.xref, "Contents", f"{ref} 0 R")
    doc.xref_set_key(page.xref, "Resources", f"<</Font<</F {face.ref} 0 R>>>>")
    page = doc.reload_page(page)
    shapes = [c for s in page.get_texttrace() for c in s["chars"]]
    return bool(shapes) and shapes[0][1] > 0 and min(page.get_pixmap(colorspace=pdf.csGRAY).samples) < 128


def change(data, number, target, value, font=None, kerns=None):
    """Replace one run of text.

    `font` holds letters the PDF lacks: a font file, or a dict with "file" and "fit" (size, width
    and stroke relative to the text). `kerns(name, file)` may return a function that gives the pair
    spacing of two letters in font sizes.
    """
    value = value.strip()
    require(value and value.isprintable() and len(value) <= 2000,
            "Enter one printable line of up to 2,000 characters.")
    doc, page = open_pdf(data, number)
    page.set_rotation(0)
    model, spans, _, old = index(data, page)
    span = next((s for s in spans if s["id"] == target), None)
    require(span, "Select an editable text run.")
    region = span["region"]
    require(value != region.text, "No visible change.")
    if font:
        font = dict(font) if isinstance(font, dict) else dict(file=font)
        font.update(face=pdf.Font(fontbuffer=font["file"]), fit=tuple(font.get("fit", (1, 1, 0))),
                    name="GE" + sha1(font["file"]).hexdigest()[:10])
    edit = Edit(model, font, kerns)
    edit.set(region, value)
    if shaped(region.text + value):
        fresh = [u for units in edit.lines.values() for u in units if not u.g]
        require(not any(shaped(u.text) for u in fresh),
                "This script joins its letters, so new words cannot be set in the PDF's own font.")
    writer = Writer(data, edit)
    result = writer.run()
    verify(data, number, result, edit, writer, old, page)
    return result


def relayer(data, n, items):
    """Change the invisible text that recognition programs put over a scan.

    `items` are (outline of the old words on the unturned page, [(outline, new text, font file)]).
    The new text takes the old one's place in the reading order. Returns the file and the items
    for which there was no such text.
    """
    page = open_pdf(data, n)[1]
    page.set_rotation(0)
    model = Model(data, page)
    writer = Writer(data, Edit(model))
    hidden = [s for s in model.shows if s.tr == 3 and s.glyphs]
    gone, first, missed = {}, {}, []
    for item in items:
        area = [pdf.Point(p) for p in item[0]]
        across, down = area[1] - area[0], area[3] - area[0]
        inside = []
        for s in hidden:
            hit, words = set(), [[]]
            for g in s.glyphs:
                words[-1].append(g)
                if not g.text.strip():
                    words.append([])
                u, v = g.u + g.w / 2, s.v - .3 * s.em
                spot = pdf.Point(u*s.d[0] + v*s.n[0], u*s.d[1] + v*s.n[1]) - area[0]
                a, b = ((spot.x*k.x + spot.y*k.y) / max(1e-6, k.x**2 + k.y**2) for k in (across, down))
                if 0 <= a <= 1 and -.15 <= b <= 1.15 and g not in gone and g.text.strip():
                    hit.add(g)
            # Such text is seldom exactly in place, so whole words are taken.
            words = [[g for g in w if g.text.strip()] for w in words]
            taken = [g for w in words if w and 2 * sum(g in hit for g in w) > len(w) for g in w]
            if taken:                          # With the spaces between them
                inside += [g for g in s.glyphs if taken[0].k <= g.k <= taken[-1].k and g not in gone]
        if not inside:
            missed.append(item)
            continue
        gone.update(dict.fromkeys(inside))
        first.setdefault(inside[0].show, []).append((inside[0].k, item[1]))
    for s in {g.show for g in gone}:
        rest, out, pen = [g for g in s.glyphs if g not in gone], [], s.start

        def run(glyphs, pen, end=None):
            array = []
            for g in glyphs:
                if abs(g.u - pen) > 1e-5 * max(1, s.per) and s.per:
                    array.append(number(-(g.u - pen) / s.per * 1000))
                array.append(ByteStringObject(g.code))
                pen = g.u + g.w + (s.tc + (s.tw if g.code == b" " else 0)) * s.along
            if end is not None and s.per:
                array.append(number(-(end - pen) / s.per * 1000))
            return [([ArrayObject(array)], b"TJ")] if array else [], pen
        args, op = model.streams[s.path]["ops"][s.op]
        if op == b'"':
            out += [([args[0]], b"Tw"), ([args[1]], b"Tc")]
        if op in (b"'", b'"'):
            out.append(([], b"T*"))
        done = 0
        for k, rows in sorted(first.get(s, ()), key=lambda t: t[0]):
            part, _ = run([g for g in rest if done <= g.k < k], pen)
            out += part + writer.unseen(s, rows) + [([number(v) for v in s.tm], b"Tm")]
            done, pen = k, s.start
        out += run([g for g in rest if g.k >= done], pen, s.end if s.chained else None)[0]
        if s in first and not s.chained:       # Later instructions count from the start of the line
            out.append(([number(v) for v in s.line], b"Tm"))
        writer.swap[s.path, s.op] = out
        for i in s.marks:
            writer._unmark(s.path, i)
    if not gone:
        return data, missed
    writer._streams()
    result = writer.doc.tobytes(garbage=1, deflate=True)
    updated = open_pdf(result, n)[1]
    updated.set_rotation(0)
    require(not ImageChops.difference(render(page), render(updated)).getbbox(), "The hidden text could not be changed.")
    return result, missed


def verify(data, number, result, edit, writer, old, page):
    """Open the result again and check that only the edited lines differ, and as intended."""
    model = edit.model
    updated = open_pdf(result, number)[1]
    updated.set_rotation(0)
    new, k, i = scan(updated), 0, 0
    starts = {s.first: s for s in writer.expected if s.glyphs and hasattr(s, "first")}
    bad = "Could not verify the same font and baseline."
    while i < len(old):
        s = starts.get(i)
        if s is None:
            require(k < len(new) and same(old[i], new[k]), "This would move other text. Try a different length.")
            i, k = i + 1, k + 1
            continue
        like = s.glyphs[0].trace
        for j, (g, text, u, face, fit) in enumerate(writer.expected[s]):
            slack = .05 + .0006 * s.em * j     # Some viewers round letter widths
            require(k < len(new), bad)
            c, own = new[k], face is s.face
            x, y = u*s.d[0] + s.v*s.n[0], u*s.d[1] + s.v*s.n[1]
            require(abs(c[2][0] - x) < slack and abs(c[2][1] - y) < slack and alike(c[8:10], like[8:10])
                    and (not text.strip() or c[1] > 0) and (not own or alike(c[4:7], like[4:7])), bad)
            if g:
                require(c[:2] == g.trace[:2], bad)
            elif not own and not isinstance(face, Stand) or own and text.strip():
                read = LIGATURES.get(chr(c[0]), chr(c[0]))
                require(read[0] == text[0] or read in ALIKE.get(text, "") or c[0] == 65533, bad)
            k += 1
        i += len(s.glyphs)
    require(k == len(new), bad)
    before, after = render(page), render(updated)
    diff = ImageChops.difference(before, after)
    require(diff.getbbox(), "No visible change.")
    scale, draw = preview_scale(page), ImageDraw.Draw(diff)
    # Allow for antialiasing, which covers more of the page at reduced scales.
    pad = max(2, 2 / scale)
    boxes = list(writer.boxes)
    for s, seq in writer.expected.items():
        side, up = .45 * s.em, 1.25 * s.em     # Room for what reaches out of a letter's own box
        for g, _, u, face, _ in seq:
            if g is None or abs(u - g.u) > 1e-4:
                box = pdf.Rect(u*s.d[0] + s.v*s.n[0], u*s.d[1] + s.v*s.n[1],
                               (u + s.em)*s.d[0] + s.v*s.n[0], (u + s.em)*s.d[1] + s.v*s.n[1]).normalize()
                boxes.append(box + ((-side, -up, side, up / 2) if s.d == (1, 0) else (-up, -up, up, up)))
        boxes += [pdf.Rect(g.trace[3]) + (-side, -side, side, side) for g in s.glyphs]
    clash(before, page, edit, scale)
    for box in boxes:
        box = box + (-pad, -pad, pad, pad)
        draw.rectangle((floor(box.x0*scale), floor(box.y0*scale), ceil(box.x1*scale), ceil(box.y1*scale)), fill=0)
    require(not diff.getbbox(), "Unexpected differences outside the edited area.")


def same(a, b):
    """Compare glyphs, allowing only for rounding in stored positions."""
    return a[:2] == b[:2] and alike(a[4:], b[4:]) and all(
        abs(x - y) < .03 for x, y in zip((*a[2], *a[3]), (*b[2], *b[3])))


def alike(a, b):
    """Compare fonts, sizes, colours and directions. Writing a number like 26/255 again can change
    its last digit, which is no change of the text."""
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(map(alike, a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-5 * max(1, abs(a))
    return a == b


def clash(before, page, edit, scale):
    """Refuse a line that grows over something printed there."""
    for p, units in edit.lines.items():
        a, b = edit.extent(units)
        for x0, x1 in ((a, p.x0 - .3 * p.em), (p.x1 + .3 * p.em, b)):
            corner = [x*p.d[0] + (p.v + v*p.em)*p.n[0] for x in (x0, x1) for v in (0, -.45)], \
                     [x*p.d[1] + (p.v + v*p.em)*p.n[1] for x in (x0, x1) for v in (0, -.45)]
            box = pdf.Rect(min(corner[0]), min(corner[1]), max(corner[0]), max(corner[1]))
            if x1 - x0 < .1 * p.em:            # Letters may reach a little out of their own width
                continue
            require((page.rect + (-.5, -.5, .5, .5)).contains(box), "Text would leave the page.")
            if any(s.kind == "image" and pdf.Rect(s.box).contains(box) for s in edit.model.shapes) or \
                    p.d not in ((1, 0), (0, 1), (0, -1), (-1, 0)) or edit.model.decor(p) or edit.model.leaders(p) or \
                    p in edit.model.fills or len(edit.lines) > 1 or any(edit.model.dotted(p)):
                continue
            part = before.crop((ceil(box.x0*scale), ceil(box.y0*scale), max(ceil(box.x0*scale) + 1, floor(box.x1*scale)),
                                max(ceil(box.y0*scale) + 1, floor(box.y1*scale))))
            require(max(high - low for low, high in part.getextrema()) < 60, "Text would overlap nearby content.")
