"""Find and change the pictures drawn by a PDF page's own instructions.

The page is never turned into a picture. Drawing instructions are read, the ones that draw a
changed picture are replaced, and everything else is written back in the same order.
"""
import hashlib
from dataclasses import dataclass, field
from io import BytesIO

import numpy as np
from pypdf import PdfReader
from pypdf.generic import ArrayObject, ContentStream, DictionaryObject, FloatObject, NameObject

from .model import FULL, apply, placement

INLINE = b"INLINE IMAGE"
PATH = {b"m", b"l", b"c", b"v", b"y", b"h", b"re"}
PAINT = {b"S", b"s", b"f", b"F", b"f*", b"B", b"B*", b"b", b"b*", b"n"}
# Instructions whose effect lasts until the graphics state is restored.
STATE = {b"cm", b"w", b"J", b"j", b"M", b"d", b"ri", b"i", b"gs", b"CS", b"cs", b"SC", b"SCN",
         b"sc", b"scn", b"G", b"g", b"RG", b"rg", b"K", b"k", b"Tc", b"Tw", b"Tz", b"TL", b"Tf",
         b"Tr", b"Ts"}
# Which resource an instruction names, and which operand holds the name.
NAMED = {b"Do": ("/XObject", 0), b"gs": ("/ExtGState", 0), b"Tf": ("/Font", 0),
         b"cs": ("/ColorSpace", 0), b"CS": ("/ColorSpace", 0), b"sh": ("/Shading", 0),
         b"scn": ("/Pattern", -1), b"SCN": ("/Pattern", -1), b"BDC": ("/Properties", 1),
         b"DP": ("/Properties", 1)}
MAX_DEPTH = 12
LOCKED = "This picture is part of a blended group and can not be changed on its own."


@dataclass
class Found:
    """One use of a picture on a page."""
    id: str
    ctm: np.ndarray                            # Unit square (y up) to PDF page space
    ref: int                                   # Object number, 0 for inline pictures
    info: dict
    frame: list                                # Visible part of the picture, as fractions (y down)
    masked: bool                               # Cut by a shape, or drawn with a mask or pattern
    locked: str | None
    z: int
    op: tuple = None


@dataclass
class State:
    ctm: np.ndarray = field(default_factory=lambda: np.eye(3))
    clips: list = field(default_factory=list)  # (points in page space, is a plain rectangle)
    alpha: float = 1.0
    plain: bool = True                         # No blend mode or soft mask in force
    ops: list = field(default_factory=list)    # State instructions since this level began

    def copy(self):
        return State(self.ctm, list(self.clips), self.alpha, self.plain, [])


def resolve(value):
    return value.get_object() if hasattr(value, "get_object") else value


def matrix(values):
    a, b, c, d, e, f = (float(v) for v in values)
    return np.array([[a, b, 0], [c, d, 0], [e, f, 1]])


def cm(m):
    return [FloatObject(f"{v:.6f}") for v in (*m[0, :2], *m[1, :2], *m[2, :2])], b"cm"


def _numbers(*values):
    return [FloatObject(f"{float(v):.4f}") for v in values]


def outline(points):
    """Path instructions for a polygon."""
    ops = [(_numbers(*points[0]), b"m")]
    ops += [(_numbers(*p), b"l") for p in points[1:]]
    return ops + [([], b"h")]


def inherited(page, key):
    node = page
    for _ in range(64):
        if key in node:
            return resolve(node[key])
        if "/Parent" not in node:
            return None
        node = resolve(node["/Parent"])
    return None


class Walker:
    """Follows a page's instructions, keeping the graphics state.

    `changes` maps an id to a function(found, state) returning the instructions to draw instead.
    Without changes it only collects what is there.
    """

    def __init__(self, reader, number, changes=None, after=None, prefix="GE"):
        self.reader, self.page = reader, reader.pages[number]
        self.changes, self.after = changes or {}, after or {}
        self.resources = inherited(self.page, "/Resources") or DictionaryObject()
        self.found, self.out = [], []
        self.extra = {}                        # New page resources: category -> {name: text}
        self.prefix, self.counter = prefix, 0
        self.stack, self.state = [], State()
        self.path, self.clip = [], None

    # Names ---------------------------------------------------------------------------------

    def name(self, category, value):
        """Register a page resource and return its name."""
        taken = resolve(self.resources.get(category)) or {}
        known = self.extra.setdefault(category, {})
        for name, old in known.items():
            if old == value:
                return NameObject(name)
        while True:
            self.counter += 1
            name = f"/{self.prefix}{self.counter}"
            if name not in taken and name not in known:
                known[name] = value
                return NameObject(name)

    def _rename(self, args, op, resources):
        """Make a form's instruction use names that work on the page itself."""
        if op not in NAMED or resources is self.resources:
            return args
        category, at = NAMED[op]
        if not args or not isinstance(args[at], NameObject):
            return args
        table = resolve(resources.get(category)) or {}
        if args[at] not in table:              # A built-in such as /DeviceRGB
            return args
        value = table.raw_get(args[at]) if hasattr(table, "raw_get") else table[args[at]]
        args = list(args)
        args[at] = self.name(category, text(value))
        return args

    # Walking -------------------------------------------------------------------------------

    def run(self):
        contents = self.page.get_contents()
        self._emit([], b"q")
        self._enter()
        if contents is not None:
            self._walk(contents.operations, self.resources, "", None, True, 0)
        while self.stack:
            self._emit([], b"Q")
            self._leave()
        return self

    def _emit(self, args, op):
        self.out.append((args, op))

    def _enter(self):
        self.stack.append(self.state)
        self.state = self.state.copy()

    def _leave(self):
        self.state = self.stack.pop()

    def _keep(self, args, op):
        self._emit(args, op)
        self.state.ops.append((args, op))

    def _walk(self, operations, resources, path, locked, write, depth):
        """Process instructions. `write` is off inside forms that stay as they are."""
        count = 0
        floor = len(self.stack)
        for args, op in operations:
            if op == b"q":
                if write:
                    self._emit(args, op)
                self._enter()
            elif op == b"Q":
                if len(self.stack) > floor:    # Ignore restores that match nothing
                    if write:
                        self._emit(args, op)
                    self._leave()
            elif op in (b"Do", INLINE):
                key = f"{path}{count}"
                count += 1
                self._draw(args, op, resources, key, locked, write, depth)
            else:
                self._step(args, op, resources, write)
        while len(self.stack) > floor:
            if write:
                self._emit([], b"Q")
            self._leave()

    def _step(self, args, op, resources, write):
        given = args
        if write:
            args = self._rename(args, op, resources)
        state = self.state
        if op in PATH:
            self.path.append((args, op))
        elif op in (b"W", b"W*"):
            self.clip = op
        elif op in PAINT:
            if self.clip:
                state.clips.append(self._region())
                state.ops += [*self.path, ([], self.clip), ([], b"n")]
            self.path, self.clip = [], None
        elif op in STATE:
            state.ops.append((args, op))
            if op == b"cm":
                state.ctm = matrix(args) @ state.ctm
            elif op == b"gs":
                self._look(given, resources)
        if write:
            self._emit(args, op)

    def _look(self, args, resources):
        """Note opacity, blending and soft masks set by a graphics state."""
        table = resolve(resources.get("/ExtGState")) or {}
        if args[0] not in table:
            return
        entry = resolve(table[args[0]])
        if "/ca" in entry:
            self.state.alpha = float(resolve(entry["/ca"]))
        if "/BM" in entry or "/SMask" in entry:
            blend = resolve(entry.get("/BM", "/Normal"))
            blend = blend[0] if isinstance(blend, ArrayObject) and blend else blend
            mask = resolve(entry.get("/SMask", "/None"))
            self.state.plain = blend in ("/Normal", "/Compatible") and mask == "/None"

    def _region(self):
        """The clip path as page points, and whether it is one plain rectangle."""
        points, curved, parts = [], False, 0
        for args, op in self.path:
            v = [float(a) for a in args]
            if op == b"re":
                x, y, w, h = v
                points += [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
                parts += 1
            elif op in (b"m", b"l"):
                points.append((v[0], v[1]))
                parts += op == b"m"
            elif op in (b"c", b"v", b"y"):
                points += list(zip(v[::2], v[1::2]))
                curved = True
        if not points:
            return np.zeros((1, 2)), True
        if len(points) == 5 and points[0] == points[4]:
            points.pop()
        return apply(points, self.state.ctm), parts == 1 and not curved and len(points) == 4

    # Pictures ------------------------------------------------------------------------------

    def _draw(self, args, op, resources, key, locked, write, depth):
        if op == INLINE:
            settings = args["settings"]
            info = dict(width=int(settings.get("/W", settings.get("/Width", 0))),
                        height=int(settings.get("/H", settings.get("/Height", 0))),
                        format="Inline", bytes=len(args["data"]))
            stencil = bool(settings.get("/IM", settings.get("/ImageMask", False)))
            self._picture(Found(f"i{key}", self.state.ctm, 0, info, FULL, stencil, locked,
                                len(self.found), (args, op)), args, op, write)
            return
        table = resolve(resources.get("/XObject")) or {}
        raw = table.raw_get(args[0]) if args[0] in table and hasattr(table, "raw_get") else None
        thing = resolve(raw)
        if thing is None or not hasattr(thing, "get"):
            if write:
                self._emit(args, op)
            return
        new = self._rename(args, op, resources) if write else args
        if thing.get("/Subtype") == "/Image":
            info = dict(width=int(resolve(thing.get("/Width", 0))),
                        height=int(resolve(thing.get("/Height", 0))), format=_format(thing))
            self._picture(Found(f"i{key}", self.state.ctm, getattr(raw, "idnum", 0), info, FULL,
                                bool(resolve(thing.get("/ImageMask", False))), locked,
                                len(self.found), (new, op)), new, op, write)
        elif thing.get("/Subtype") == "/Form" and depth < MAX_DEPTH:
            self._form(thing, new, op, resources, key, locked, write, depth)
        elif write:
            self._emit(new, op)

    def _form(self, form, args, op, resources, key, locked, write, depth):
        inside = f"i{key}."
        expand = write and any(k.startswith(inside) for k in (*self.changes, *self.after))
        blended = "/Group" in form and (self.state.alpha < 1 or not self.state.plain)
        if blended or "/OC" in form:
            locked = locked or LOCKED
        if write and not expand:
            self._emit(args, op)
        if expand:
            self._emit([], b"q")
        self._enter()
        kept, self.path, self.clip = (self.path, self.clip), [], None
        steps = []
        if "/Matrix" in form:
            steps.append(([FloatObject(v) for v in resolve(form["/Matrix"])], b"cm"))
        x0, y0, x1, y1 = (float(resolve(v)) for v in resolve(form["/BBox"]))
        steps += [(_numbers(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)), b"re"),
                  ([], b"W"), ([], b"n")]
        for a, o in steps:
            self._step(a, o, self.resources, expand)
        own = resolve(form.get("/Resources")) or resources
        try:
            operations = ContentStream(form, self.reader).operations
        except Exception:                      # Unreadable form: leave it alone
            operations = []
        self._walk(operations, own, f"{key}.", locked, expand, depth + 1)
        self.path, self.clip = kept
        if expand:
            self._emit([], b"Q")
        self._leave()

    def _picture(self, found, args, op, write):
        self._visible(found)
        self.found.append(found)
        if not write:
            return
        if found.id in self.changes:
            self._outside(self.changes[found.id](found, self))
        else:
            self._emit(args, op)
        if found.id in self.after:
            self._outside(self.after[found.id](found, self))

    def _visible(self, found):
        """Work out which part of the picture its clip paths leave visible."""
        if abs(np.linalg.det(found.ctm[:2, :2])) < 1e-9:
            found.locked = found.locked or "This picture has no area."
            return
        back = np.linalg.inv(found.ctm)
        x0, y0, x1, y1 = 0., 0., 1., 1.
        for points, plain in self.state.clips:
            p = apply(points, back)
            low, high = p.min(0), p.max(0)
            square = plain and (np.minimum(abs(p - low), abs(p - high)) < .004).all()
            covers = square and (low <= .004).all() and (high >= .996).all()
            if not square:
                found.masked = True
            if not covers:
                x0, y0 = max(x0, low[0]), max(y0, low[1])
                x1, y1 = min(x1, high[0]), min(y1, high[1])
        found.masked |= not self.state.plain
        if x1 - x0 < .002 or y1 - y0 < .002:
            found.locked = found.locked or "This picture is hidden."
            return
        found.frame = [float(x0), float(1 - y1), float(x1), float(1 - y0)]

    def _outside(self, instructions):
        """Leave every open state, draw, then return to exactly the same states."""
        levels = [s.ops for s in self.stack[1:]] + [self.state.ops]
        for _ in levels:
            self._emit([], b"Q")
        self.out += instructions
        for ops in levels:
            self._emit([], b"q")
            self.out += ops

    def flat(self):
        """All state instructions in force, for drawing a picture under its own mask."""
        return [o for s in self.stack[1:] for o in s.ops] + self.state.ops

    # Result --------------------------------------------------------------------------------

    def stream(self):
        made = ContentStream(None, None)
        made.operations = self.out
        return made.get_data()

    def resource_text(self):
        """The page's resources with the new names added, as PDF source."""
        parts = []
        for key in {*self.resources, *self.extra}:
            if key not in self.extra:
                parts.append(f"{key} {text(self.resources.raw_get(key))}")
                continue
            old = resolve(self.resources.get(key)) or DictionaryObject()
            entries = {k: text(old.raw_get(k)) for k in old} | self.extra[key]
            parts.append(f"{key} <<{' '.join(f'{k} {v}' for k, v in entries.items())}>>")
        return f"<<{' '.join(parts)}>>"


def text(value):
    out = BytesIO()
    value.write_to_stream(out)
    return out.getvalue().decode("latin-1")


def _format(thing):
    filters = resolve(thing.get("/Filter", []))
    last = filters[-1] if isinstance(filters, ArrayObject) and filters else filters
    return {"/DCTDecode": "JPEG", "/JPXDecode": "JPEG 2000", "/CCITTFaxDecode": "Fax",
            "/JBIG2Decode": "JBIG2"}.get(last if isinstance(last, str) else "", "PNG")


FLIP = np.array([[1, 0, 0], [0, -1, 0], [0, 1, 1]], float)


def upright(found, to_page):
    """The visible quad in page pixels, the visible part of the picture, and its turn matrix.

    Many producers store pictures bottom-up and mirror them back when drawing. Everything
    outside this module sees such a picture the right way up.
    """
    mirrored = np.linalg.det((found.ctm @ to_page)[:2, :2]) > 0
    x0, y0, x1, y1 = found.frame
    if mirrored:
        y0, y1 = 1 - y1, 1 - y0
    turned = FLIP if mirrored else np.eye(3)
    whole = turned @ FLIP @ found.ctm @ to_page          # Upright fractions to page pixels
    return apply([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], whole), [x0, y0, x1, y1], turned


def picture_matrix(quad, crop, flip_h, flip_v, back, turned=None):
    """Matrix for `cm` before drawing a picture. `back` maps page pixels to PDF space."""
    m = placement(quad, crop, flip_h, flip_v)
    if turned is not None:                     # Stored fractions to upright fractions
        m = np.linalg.inv(turned) @ m
    return FLIP @ m @ back


def digest(doc, ref):
    """Equal for equal pictures, even when a file stores copies."""
    if not ref:
        return None
    h = hashlib.sha1(doc.xref_stream_raw(ref) or b"")
    kind, value = doc.xref_get_key(ref, "SMask")
    if kind == "xref":
        h.update(doc.xref_stream_raw(int(value.split()[0])) or b"")
    h.update(doc.xref_get_key(ref, "ColorSpace")[1].encode())
    return h.hexdigest()[:16]


def reader(data):
    return PdfReader(BytesIO(data))
