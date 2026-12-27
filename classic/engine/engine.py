"""Conservative content-stream edits. Never draw over an existing string."""
from hashlib import sha1
from io import BytesIO
from math import ceil, floor

import pymupdf as pdf
from PIL import Image, ImageChops, ImageDraw
from pypdf import PdfReader
from pypdf.generic import ArrayObject, ByteStringObject, ContentStream, FloatObject, NameObject


LABEL = "Edited with GlyphEdit: text in this image was replaced."
COPY_LABEL = "Editable copy made from an image with GlyphEdit. Not the original document."
GAP = -160  # Thousandths of the font size. Wider gaps read as spaces.
MAX_PAGE = 14400  # Largest page side in points that PDF viewers commonly support.


class MissingLetters(ValueError):
    """The PDF's font has no known shape for some letters."""

    def __init__(self, letters):
        super().__init__("No verified font codes for " + repr("".join(letters)))
        self.letters = letters


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def open_pdf(data, number):
    require(data.startswith(b"%PDF-"), "Choose a PDF file.")
    doc = pdf.open(stream=data, filetype="pdf")
    require(not doc.needs_pass and not doc.metadata.get("encryption"),
            "Encrypted documents are unsupported.")
    require(0 <= number < len(doc), "Page unavailable.")
    page = doc[number]
    require(0 < page.rect.width <= MAX_PAGE and 0 < page.rect.height <= MAX_PAGE,
            "Page size outside the preview limit.")
    return doc, page


def scan(page):
    """Group visible glyphs by paint sequence. Include invisible text in indexing."""
    return [c + (s["font"], s["size"], s["color"], s["type"], s["dir"], s["opacity"])
            for s in page.get_texttrace() for c in s["chars"]]


def bounds(chars):
    box = pdf.Rect()
    for c in chars:
        box |= pdf.Rect(c[3])
    return box


def split(parts, run, step):
    """List a run as (character, code, spacing before it).

    Many exporters write a space as a wide gap between glyphs. Such a gap has no code.
    """
    units, spacing, position = [], 0, 0
    for part in parts:
        if not isinstance(part, (bytes, str)):
            spacing += float(part)
            continue
        raw = part.original_bytes
        for k in range(0, len(raw), step):
            char = chr(run[position][0])
            position += 1
            if spacing <= GAP and units and units[-1][0] != " " and char != " ":
                units.append((" ", None, spacing))
                spacing = 0
            units.append((char, raw[k:k+step], spacing))
            spacing = 0
    return units


def compose(units, value, codes):
    """Replace only the characters that differ, keeping all other spacing."""
    old = [u[0] for u in units]
    head = 0
    while head < min(len(old), len(value)) and old[head] == value[head]:
        head += 1
    tail = 0
    while tail < min(len(old), len(value)) - head and old[-1-tail] == value[-1-tail]:
        tail += 1
    gaps = sorted(u[2] for u in units if u[1] is None)
    middle, missing = [], set()
    for char in value[head:len(value)-tail]:
        if char == " " and gaps:
            middle.append((char, None, gaps[len(gaps) // 2]))
        elif char in codes:
            middle.append((char, codes[char], 0))
        else:
            missing.add(char)
    if missing:
        raise MissingLetters(sorted(missing))
    result = units[:head] + middle + units[len(units)-tail:]
    # Spacing before the first glyph positions the whole run.
    if not head and units[0][2]:
        result[0] = result[0][:2] + (units[0][2],)
    require(result[0][1] is not None and result[-1][1] is not None,
            "Remove spaces from the start and end.")
    return result


def encode(units, last=0):
    items, raw = [], b""
    for _, code, spacing in units:
        if spacing:
            if raw:
                items.append(ByteStringObject(raw))
                raw = b""
            items.append(FloatObject(round(spacing, 4)))
        raw += code or b""
    items.append(ByteStringObject(raw))
    if last:
        items.append(FloatObject(round(last, 4)))
    return ArrayObject(items)


def same(old, new):
    """Compare glyphs, allowing only for rounding in stored positions."""
    return len(old) == len(new) and all(
        a[:2] == b[:2] and a[4:] == b[4:] and
        all(abs(x - y) < .02 for x, y in zip((*a[2], *a[3]), (*b[2], *b[3])))
        for a, b in zip(old, new))


def index(data, page):
    require(not page.rotation, "Set the page rotation to zero before indexing.")
    require(page.parent.get_sigflags() <= 0 and not any(
        w.field_type == pdf.PDF_WIDGET_TYPE_SIGNATURE for w in page.widgets()),
        "Signature fields detected. Editing disabled.")
    reader = PdfReader(BytesIO(data))
    source = reader.pages[page.number]
    stream = source.get_contents()
    require(stream is not None, "No text stream on this page.")
    fonts = {name: (kind, base, encoding) for _, _, kind, base, name, encoding
             in page.get_fonts()}
    chars = scan(page)
    cursor, font, stack, em = 0, None, [], 0
    spans, maps = [], {}
    for i, (args, op) in enumerate(stream.operations):
        if op == b"q":
            stack.append((font, em))
        elif op == b"Q":
            font, em = stack.pop() if stack else (None, 0)
        elif op == b"Tf":
            font, em = str(args[0])[1:], float(args[1])
        elif op == b"Do":
            obj = source["/Resources"]["/XObject"][args[0]]
            require(obj.get("/Subtype") == "/Image", "Nested graphics are view-only.")
        elif op in (b"Tj", b"TJ", b"'", b'"'):
            require(font in fonts, "Unresolved font reference.")
            kind, base, encoding = fonts[font]
            wide = kind == "Type0"
            require((wide and encoding == "Identity-H") or kind in ("Type1", "TrueType", "MMType1"),
                    "Unsupported character encoding.")
            parts = args[0] if op == b"TJ" else [args[-1]]
            raw = b"".join(p.original_bytes for p in parts if isinstance(p, (bytes, str)))
            step = 2 if wide else 1
            require(len(raw) % step == 0, "Incomplete character code.")
            start = cursor
            cursor += len(raw) // step
            run = chars[start:cursor]
            require(len(run) == cursor - start, "Cannot align text and drawing commands.")
            codes = maps.setdefault(font, {})
            if base in pdf.Base14_fontnames[:12] and encoding == "WinAnsiEncoding":
                codes.update({chr(k): bytes([k]) for k in range(32, 127)})
            for j, c in enumerate(run):
                if c[1] > 0 and c[0] != 65533:
                    codes[chr(c[0])] = raw[j*step:(j+1)*step]
            if not run:
                continue
            units = split(parts, run, step)
            value = "".join(u[0] for u in units)
            if value in (LABEL, COPY_LABEL) or not value.strip() or not value.isprintable() or any(
                c[7] != 0 or c[8] != run[0][8] or 0 not in c[8] or not c[9] or c[1] <= 0
                for c in run):
                continue
            box = bounds(run)
            if box.is_empty or not page.rect.contains(box):
                continue
            spans.append(dict(id=i, text=value, box=list(box), font=base,
                              size=round(run[0][5], 2), key=font, em=em, start=start,
                              count=len(run), units=units))
    require(cursor == len(chars), "Cannot align text and drawing commands.")
    return stream, spans, maps, chars


def preview_scale(page):
    """Use 144 dpi, reduced on large pages so no side exceeds 4400 pixels."""
    return min(2, 4400 / max(page.rect.width, page.rect.height))


def render(page):
    scale = preview_scale(page)
    pix = page.get_pixmap(matrix=pdf.Matrix(scale, scale))
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def rewrite(data, number, stream, target, array, other=None):
    """Write one changed text operation to a new stream for this page only.

    `other` sets it in another font, given as (name, file, the font's own name, size).
    """
    doc, page = open_pdf(data, number)
    turn = page.rotation
    page.set_rotation(0)
    ops = list(stream.operations)
    args, op = ops[target]
    before = []
    if op == b'"':
        before = [([args[0]], b"Tw"), ([args[1]], b"Tc")]
    if op in (b"'", b'"'):
        before.append(([], b"T*"))
    drawn = [([array], b"TJ")]
    if other:
        name, file, own, em = other
        page.insert_font(fontname=name, fontbuffer=file)
        drawn = [([NameObject("/" + name), FloatObject(em)], b"Tf"), *drawn,
                 ([NameObject("/" + own), FloatObject(em)], b"Tf")]
    ops[target:target+1] = before + drawn
    changed = ContentStream(None, None)
    changed.operations = ops
    # A new stream avoids changing other pages that share the original.
    ref = doc.get_new_xref()
    doc.update_object(ref, "<<>>")
    doc.update_stream(ref, changed.get_data())
    page.set_contents(ref)
    page.set_rotation(turn)
    result = doc.tobytes(garbage=1, deflate=True)
    updated = open_pdf(result, number)[1]
    updated.set_rotation(0)
    return result, updated, scan(updated)


def change(data, number, target, value, font=None):
    """Replace one run of text. `font` is a file to set all of it in instead of the PDF's own."""
    require(value.strip() and value.isprintable() and len(value) <= 2000,
            "Enter one printable line of up to 2,000 characters.")
    doc, page = open_pdf(data, number)
    page.set_rotation(0)
    stream, spans, maps, old = index(data, page)
    span = next((s for s in spans if s["id"] == target), None)
    require(span, "Select an editable text run.")
    other = None
    if font:
        face, name = pdf.Font(fontbuffer=font), "GE" + sha1(font).hexdigest()[:10]
        lost = sorted({c for c in value if not face.has_glyph(ord(c))})
        require(not lost, "That font does not have these letters: " + " ".join(lost))
        units = [(c, face.has_glyph(ord(c)).to_bytes(2, "big"), 0) for c in value]
        if span["units"][0][2]:                # Spacing before the first glyph places the run
            units[0] = (*units[0][:2], span["units"][0][2])
        other = (name, font, span["key"], span["em"])
    else:
        units = compose(span["units"], value, maps[span["key"]])
    text = "".join(u[0] for u in units if u[1] is not None)
    a = span["start"]
    b, end = a + span["count"], a + len(text)
    result, updated, new = rewrite(data, number, stream, target, encode(units), other)
    along = old[a][8]
    if len(new) - end == len(old) - b and b < len(old):
        # Text later on the same line starts where this run ends. Hold it in place.
        shift = sum((n - o) * d for n, o, d in zip(new[end][2], old[b][2], along))
        if abs(shift) >= .02:
            result, updated, new = rewrite(data, number, stream, target,
                                           encode(units, shift / span["size"] * 1000), other)
    run = new[a:end]
    require(same(old[:a], new[:a]) and same(old[b:], new[end:]),
            "This would move other text. Try a different length.")
    look = 5 if font else 4                    # The font's name comes first
    require("".join(chr(c[0]) for c in run) == text and
            all(c[1] > 0 and c[look:] == old[a][look:] for c in run) and
            all(abs(x - y) < .02 for x, y in zip(run[0][2], old[a][2])),
            "Could not verify the same font and baseline.")
    box = bounds(run)
    require(updated.rect.contains(box), "Text would leave the page.")
    original = pdf.Rect(span["box"])
    for c in old[:a] + old[b:]:
        if box.intersects(c[3]) and not original.intersects(c[3]):
            raise ValueError("Text would overlap another run.")
    diff = ImageChops.difference(render(page), render(updated))
    require(diff.getbbox(), "No visible change.")
    scale = preview_scale(page)
    # Allow for antialiasing, which covers more of the page at reduced scales.
    pad = max(2, 2 / scale)
    rise = max(span["size"] * .4, pad if scale < 2 else 0)
    x, y = (pad, rise) if along[0] else (rise, pad)
    region = (original | box) + (-x, -y, x, y)
    ImageDraw.Draw(diff).rectangle((floor(region.x0*scale), floor(region.y0*scale),
                                    ceil(region.x1*scale), ceil(region.y1*scale)), fill=0)
    require(not diff.getbbox(), "Unexpected differences outside the edited area.")
    return result
