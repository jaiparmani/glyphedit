"""Conservative content-stream edits. Never draw over an existing string."""
from io import BytesIO
from math import ceil, floor

import pymupdf as pdf
from PIL import Image, ImageChops, ImageDraw
from pypdf import PdfReader
from pypdf.generic import ByteStringObject


LABEL = "Edited with GlyphEdit: text in this image was replaced."
MAX_PAGE = 14400  # Largest page side in points that PDF viewers commonly support.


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


def index(data, page):
    require(not page.rotation, "Rotated pages are view-only.")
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
    cursor, font, stack = 0, None, []
    spans, maps = [], {}
    for i, (args, op) in enumerate(stream.operations):
        if op == b"q":
            stack.append(font)
        elif op == b"Q":
            font = stack.pop() if stack else None
        elif op == b"Tf":
            font = str(args[0])[1:]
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
            # Preserve explicit kerning by leaving positioned arrays read-only.
            if any(not isinstance(p, (bytes, str)) and p != 0 for p in parts):
                continue
            if not run or op not in (b"Tj", b"TJ"):
                continue
            value = "".join(chr(c[0]) for c in run)
            if value == LABEL or not value.strip() or not value.isprintable() or any(
                c[7] != 0 or c[8] != (1, 0) or not c[9] or c[1] <= 0 for c in run):
                continue
            box = bounds(run)
            if box.is_empty or not page.rect.contains(box):
                continue
            spans.append(dict(id=i, text=value, box=list(box), font=base,
                              size=round(run[0][5], 2), key=font, start=start))
    require(cursor == len(chars), "Cannot align text and drawing commands.")
    return stream, spans, maps, chars


def preview_scale(page):
    """Use 144 dpi, reduced on large pages so no side exceeds 4400 pixels."""
    return min(2, 4400 / max(page.rect.width, page.rect.height))


def render(page):
    scale = preview_scale(page)
    pix = page.get_pixmap(matrix=pdf.Matrix(scale, scale))
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def change(data, number, target, value):
    require(value.strip() and value.isprintable() and len(value) <= 2000,
            "Enter one printable line of up to 2,000 characters.")
    doc, page = open_pdf(data, number)
    stream, spans, maps, old = index(data, page)
    span = next((s for s in spans if s["id"] == target), None)
    require(span, "Select an editable text run.")
    codes = maps[span["key"]]
    missing = sorted(set(value) - codes.keys())
    require(not missing, "No verified font codes for " + repr("".join(missing)))
    raw = ByteStringObject(b"".join(codes[c] for c in value))
    before = render(page)
    ops = stream.operations
    ops[target] = ([raw], b"Tj")
    stream.operations = ops
    # A new stream avoids changing other pages that share the original.
    ref = doc.get_new_xref()
    doc.update_object(ref, "<<>>")
    doc.update_stream(ref, stream.get_data())
    page.set_contents(ref)
    result = doc.tobytes(garbage=1, deflate=True)
    check, updated = open_pdf(result, number)
    new = scan(updated)
    a = span["start"]
    b, end = a + len(span["text"]), a + len(value)
    run = new[a:end]
    require(old[:a] == new[:a] and old[b:] == new[end:],
            "This would move other text. Try a different length.")
    require("".join(chr(c[0]) for c in run) == value and
            all(c[1] > 0 and c[4:] == old[a][4:] for c in run) and
            run[0][2] == old[a][2], "Could not verify the same font and baseline.")
    box = bounds(run)
    require(updated.rect.contains(box), "Text would leave the page.")
    original = pdf.Rect(span["box"])
    for c in old[:a] + old[b:]:
        if box.intersects(c[3]) and not original.intersects(c[3]):
            raise ValueError("Text would overlap another run.")
    diff = ImageChops.difference(before, render(updated))
    require(diff.getbbox(), "No visible change.")
    scale = preview_scale(page)
    # Allow for antialiasing, which covers more of the page at reduced scales.
    pad = max(2, 2 / scale)
    rise = max(span["size"] * .4, pad if scale < 2 else 0)
    region = (original | box) + (-pad, -rise, pad, rise)
    ImageDraw.Draw(diff).rectangle((floor(region.x0*scale), floor(region.y0*scale),
                                    ceil(region.x1*scale), ceil(region.y1*scale)), fill=0)
    require(not diff.getbbox(), "Unexpected differences outside the edited area.")
    return result
