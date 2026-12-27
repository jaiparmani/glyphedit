"""Export pages at their original size, with a record of what was changed."""
import hashlib
import json
from io import BytesIO
from xml.sax.saxutils import escape

import cv2
import numpy as np
import pymupdf as pdf
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from engine import LABEL, relayer
from objects.pages import LABEL as IMAGE_LABEL

from objects import assets
from objects.model import FULL

from . import registry
from .catalog import BUNDLED
from .documents import Blocked, now, png
from .review import corrections

TOOL = "GlyphEdit 2"
HUMAN_EDITS = "http://cv.iptc.org/newscodes/digitalsourcetype/humanEdits"


def provenance(doc, page=None):
    """What the source was, which tools were used and every change that is in effect."""
    m = doc.meta
    active = m["snapshots"][:m["cursor"] + 1]
    exact = []
    for s in active:                           # Resetting the document takes earlier changes back
        if s.get("cleared"):
            exact = []
        pairs = [(*s["exact"], s["page"])] if "exact" in s else s.get("exact_many", [])
        exact += [dict(page=n + 1, before=a, after=b, time=s["time"], method=f"PDF text set in {s['fonts'][b]}" if b in s.get("fonts", {})
                       else "original PDF font")
                  for a, b, n in pairs if page in (None, n)]
    changes = [dict(page=e["page"] + 1, before=e["original_text"], after=e["text"],
                    font=e["font"], box=e["quad"], time=e["time"], method="image")
               for e in doc.edits(page)]
    changes += doc.objects.changes(page)
    changes += exact
    notes = [dict(page=e["page"] + 1, text=e["original"], note=e["text"], time=e["time"])
             for e in m["snapshots"][m["cursor"]].get("notes", {}).values()
             if page in (None, e["page"])]
    return dict(
        tool=TOOL, exported=now(), edited=bool(changes),
        statement=_statement(changes),
        digital_source_type=HUMAN_EDITS if changes else None,
        source=dict(name=m["name"], format=m["format"], sha256=m["sha256"], opened=m["created"]),
        engines=registry.names(), changes=changes, notes=notes,
        transcription=corrections(doc, page),
        history=[{k: s[k] for k in ("label", "time")} for s in active])


def _statement(changes):
    kinds = {c.get("kind", "text") for c in changes}
    if not kinds:
        return "Nothing was changed."
    what = "Text and images" if len(kinds) > 1 else "Text" if "text" in kinds else "Images"
    return f"{what} in this file {'was' if what == 'Text' else 'were'} changed after publication."


def xmp(record):
    text = json.dumps(record, ensure_ascii=False)
    source = f'<Iptc4xmpExt:DigitalSourceType>{HUMAN_EDITS}</Iptc4xmpExt:DigitalSourceType>' \
        if record["edited"] else ""
    return f"""<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"
 xmlns:dc="http://purl.org/dc/elements/1.1/"
 xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/"
 xmlns:glyphedit="https://github.com/jaiparmani/glyphedit/ns/1.0/">
<xmp:CreatorTool>{TOOL}</xmp:CreatorTool><xmp:ModifyDate>{record["exported"]}</xmp:ModifyDate>
<dc:description><rdf:Alt><rdf:li xml:lang="x-default">{escape(record["statement"])}</rdf:li></rdf:Alt></dc:description>
{source}<glyphedit:record>{escape(text)}</glyphedit:record>
</rdf:Description></rdf:RDF></x:xmpmeta>
<?xpacket end="w"?>""".encode()


def _short(record):
    """JPEG metadata is limited to 64 KB, so point to the full record by its hash."""
    full = json.dumps(record, ensure_ascii=False).encode()
    return {**record, "history": [], "changes": [], "changes_count": len(record["changes"]),
            "full_record_sha256": hashlib.sha256(full).hexdigest()}


def note(doc, n):
    """The visible label a changed page gets."""
    return LABEL if doc.edits(n) else IMAGE_LABEL


def stamp(image, LABEL=LABEL):
    """Add the small visible note in the bottom right corner."""
    image = image.copy()
    size = max(10, round(min(image.height * .012, image.width * .02)))
    font = ImageFont.truetype(str(BUNDLED / "opensans" / "OpenSans[wdth,wght].ttf"), size)
    draw = ImageDraw.Draw(image, "RGBA")
    width = draw.textlength(LABEL, font=font)
    while width > image.width * .94 and size > 6:
        size -= 1
        font = font.font_variant(size=size)
        width = draw.textlength(LABEL, font=font)
    pad = size * .5
    x, y = image.width - width - 2 * pad, image.height - size - 2 * pad
    draw.rectangle((x, y, image.width, image.height), fill=(255, 255, 255, 225))
    draw.text((x + pad, image.height - pad), LABEL, font=font, fill=(50, 50, 50, 255), anchor="ld")
    return image


def _notes(doc, n=None):
    return [e for e in doc.snapshot.get("notes", {}).values() if n in (None, e["page"])]


def final(doc, n, label):
    """A page as an export shows it, with its notes and label."""
    if _notes(doc, n):                         # Draw the notes exactly as the PDF shows them
        info = doc.page(n)
        with pdf.open() as out:
            page = out.new_page(width=info["width"], height=info["height"])
            image = _marked(doc, n, label)
            page.insert_image(page.rect, stream=png(np.asarray(image)), keep_proportion=False)
            _annotate(doc, page, n)
            pix = page.get_pixmap(alpha=False, annots=True)
            return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return _marked(doc, n, label)


def _marked(doc, n, label):
    image = Image.fromarray(np.asarray(doc.current(n)))
    return stamp(image, note(doc, n)) if label and (doc.edits(n) or doc.objects.edits(n)) else image


def export(doc, kind, page, quality, label, searchable=True):
    """Return (bytes, media type, file name)."""
    with doc.lock:
        if doc.meta["blocked"] and (doc.edits() or doc.objects.edits() or
                                    doc.snapshot["revision"]):
            raise Blocked(doc.meta["blocked"])
        stem = doc.meta["name"].rsplit(".", 1)[0] or "document"
        record = provenance(doc, None if kind == "pdf" else page)
        stem += "-edited" if record["edited"] else ""
        if kind != "pdf" and len(doc.meta["pages"]) > 1:
            stem += f"-page-{page + 1}"
        if kind == "png":
            return _png(doc, page, label, record), "image/png", stem + ".png"
        if kind == "jpeg":
            return _jpeg(doc, page, label, record, quality), "image/jpeg", stem + ".jpg"
        return _pdf(doc, label, record, searchable), "application/pdf", stem + ".pdf"


def _options(doc, page):
    options = {}
    dpi, profile = doc.page(page)["dpi"], doc.folder / "profile.icc"
    if dpi:
        options["dpi"] = (dpi, dpi)
    if profile.exists():
        options["icc_profile"] = profile.read_bytes()
    return options


def _png(doc, page, label, record, metadata=True):
    # Inside a PDF, notes are annotations and the picture itself stays free of them.
    image = final(doc, page, label) if metadata else _marked(doc, page, label)
    alpha = doc.folder / "alpha.png"
    if alpha.exists():
        image.putalpha(Image.open(alpha).convert("L"))
    out, info = BytesIO(), PngImagePlugin.PngInfo()
    if metadata:
        info.add_itxt("XML:com.adobe.xmp", xmp(record).decode())
        info.add_itxt("GlyphEdit provenance", json.dumps(record, ensure_ascii=False))
    image.save(out, "PNG", pnginfo=info, compress_level=4, **_options(doc, page))
    return out.getvalue()


def _jpeg(doc, page, label, record, quality):
    image = final(doc, page, label)
    alpha = doc.folder / "alpha.png"
    if alpha.exists():                         # JPEG has no transparency: show white paper
        image = Image.composite(image, Image.new("RGB", image.size, "white"),
                                Image.open(alpha).convert("L"))
    packet = xmp(record)
    if len(packet) > 60_000:
        packet = xmp(_short(record))
    out = BytesIO()
    image.save(out, "JPEG", quality=quality, subsampling=0, optimize=True, xmp=packet,
               **_options(doc, page))
    return out.getvalue()


def _text_patches(doc, n):
    """Text edits on a scan as small pictures over the untouched page."""
    edits = doc.edits(n)
    if not edits:
        return {}
    page, found = doc.current(n), {}
    for i, e in enumerate(edits):
        done = doc.preview(n, e["region_id"], e["text"], e["quad"], e["style"])
        if done is None:
            continue
        h, w = done.pixels.shape[:2]
        x, y = done.x, done.y
        meta = assets.save(doc.objects.assets, png(page[y:y+h, x:x+w]), "text")
        found[f"text{i}"] = dict(
            id=f"text{i}", page=n, type="image", origin="added", asset=meta["id"], crop=FULL,
            quad=[[x, y], [x + w, y], [x + w, y + h], [x, y + h]], flip_h=False, flip_v=False,
            opacity=1.0, hidden=False)
    return found


def _placer(doc, page, n):
    """Maps page pixels to the coordinates PDF content is written in."""
    info, back = doc.page(n), page.derotation_matrix
    sx, sy = page.rect.width / info["width"], page.rect.height / info["height"]
    return lambda p: pdf.Point(p[0] * sx, p[1] * sy) * back


def _latin(text):
    try:
        text.encode("latin-1")
        return True
    except UnicodeEncodeError:
        return False


def _rows(e):
    """The lines of an edited text. Each takes its share of the box."""
    rows, q = e["text"].split("\n"), np.array(e["quad"], float)
    for i, row in enumerate(rows):
        a, b = i / len(rows), (i + 1) / len(rows)
        yield row, np.array([q[0] + (q[3] - q[0]) * a, q[1] + (q[2] - q[1]) * a,
                             q[1] + (q[2] - q[1]) * b, q[0] + (q[3] - q[0]) * b])


def _script(text):
    """(font name, file) for invisible text. The standard font needs no file."""
    if _latin(text):
        return "helv", None
    if any("\u0900" <= c <= "\u097f" for c in text):
        return "gdev", BUNDLED / "notosansdevanagari" / "NotoSansDevanagari[wdth,wght].ttf"
    return "gtxt", BUNDLED / "opensans" / "OpenSans[wdth,wght].ttf"


def _reword(doc, out):
    """Scans that already carry invisible text get the new words in it, so search and copy agree."""
    for n in range(len(out)):
        path = doc.folder / f"t{n}.json"
        page = out[n]
        if doc.page(n)["mode"] != "image" or not doc.edits(n) or not path.exists() or not any(
                s["type"] == 3 for s in page.get_texttrace()):
            continue
        regions = {r["id"]: r for r in json.loads(path.read_text())}
        place, items = _placer(doc, page, n), []
        for e in doc.edits(n):
            rows = [([tuple(place(p)) for p in quad], row, file.read_bytes() if (file := _script(row)[1]) else None)
                    for row, quad in _rows(e) if row.strip()]
            items.append(([tuple(place(p)) for p in regions[e["region_id"]]["quad"]], rows))
        data, missed = relayer(out.tobytes(), n, items)
        out.close()
        out = pdf.open(stream=data, filetype="pdf")
        _write_unseen(out[n], [(row, [pdf.Point(p) for p in quad]) for _, rows in missed for quad, row, _ in rows])
    return out


def _text_layer(doc, page, n):
    """Invisible text over a scan, so that it can be searched, selected and read aloud.

    Only what was read or typed is written, and only on pages that carry no text of their own.
    """
    path = doc.folder / f"t{n}.json"
    if not path.exists() or page.get_text().strip():
        return
    regions = {r["id"]: r for r in json.loads(path.read_text())}
    place, items = _placer(doc, page, n), []
    for e in doc.edits(n):
        items += _rows(e)
    # An edited word hides its line and paragraph, but not the words next to it.
    edited = {e["region_id"] for e in doc.edits(n)}
    for r in regions.values():
        line = regions.get(r["parent"]) or {}
        if r["level"] == "word" and not {r["id"], r["parent"], line.get("parent")} & edited:
            items.append((r["text"], np.array(r["quad"], float)))
    _write_unseen(page, [(text, [place(p) for p in quad]) for text, quad in items])


def _write_unseen(page, items):
    fonts = {}
    for text, quad in items:
        if not text.strip():
            continue
        name, file = _script(text)
        if name not in fonts:
            fonts[name] = pdf.Font("helv") if file is None else pdf.Font(fontfile=str(file))
        start, end, top = quad[3], quad[2], quad[0]
        across, tall = abs(end - start), abs(top - start)
        natural = fonts[name].text_length(text, fontsize=tall * .8)
        if min(across, tall, natural) < .1:
            continue
        # The baseline lies a little above the bottom of the box.
        at = start + (top - start) * .22
        turn = np.degrees(np.arctan2(-(end.y - start.y), end.x - start.x))
        page.insert_text(at, text, fontsize=tall * .8, fontname=name, render_mode=3,
                         fontfile=None if file is None else str(file),
                         morph=(at, pdf.Matrix(across / natural, 1) * pdf.Matrix(float(turn))))


def _blank(doc, n, near, w, h, taken):
    """The closest empty part of the page for a note, so that it hides nothing that is printed."""
    image = doc.current(n)
    k = min(1.0, 500 / max(image.shape[:2]))
    gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None, fx=k, fy=k,
                      interpolation=cv2.INTER_AREA)
    ink = (np.abs(gray.astype(int) - cv2.medianBlur(gray, 31)) > 14).astype(np.uint8)
    for x0, y0, x1, y1 in [near, *taken]:
        ink[max(0, int(y0 * k) - 1):int(y1 * k) + 2, max(0, int(x0 * k) - 1):int(x1 * k) + 2] = 1
    rows, cols = ink.shape
    tall, wide = min(rows, int(np.ceil(h * k)) + 2), min(cols, int(np.ceil(w * k)) + 2)
    total = cv2.integral(ink)
    cover = (total[tall:, wide:] - total[:-tall, wide:] - total[tall:, :-wide]
             + total[:-tall, :-wide]).astype(float)
    y, x = np.mgrid[:cover.shape[0], :cover.shape[1]]
    away = np.hypot(np.maximum(0, np.maximum(near[0] * k - x - wide, x - near[2] * k)),
                    np.maximum(0, np.maximum(near[1] * k - y - tall, y - near[3] * k)))
    y, x = np.unravel_index(np.argmin(cover * 50 + away + .02 * np.abs(x - near[0] * k)), cover.shape)
    left, top = (x + 1) / k, (y + 1) / k
    return left, top, left + w, top + h


def _annotate(doc, page, n):
    """Corrections as real PDF annotations: a frame around the text and a yellow note beside it."""
    notes = _notes(doc, n)
    if not notes:
        return
    place, taken = _placer(doc, page, n), []
    info = doc.page(n)
    k = info["width"] / page.rect.width        # Page pixels per point
    for e in notes:
        q = np.array(e["quad"], float)
        x0, y0, x1, y1 = *q.min(0), *q.max(0)
        frame = pdf.Rect(place((x0, y0)), place((x1, y1))).normalize()
        size = float(np.clip((y1 - y0) / k * .55, 7, 14))
        words = "Correction: " + e["text"]
        width = min(pdf.get_text_length(words, fontsize=size) * 1.06 + 10, page.rect.width * .6)
        rows = int(np.ceil((pdf.get_text_length(words, fontsize=size) * 1.12 + 1) / (width - 8)))
        w, h = width * k, (rows * size * 1.35 + 6) * k
        box = _blank(doc, n, (x0, y0, x1, y1), w, h, taken)
        taken.append(box)
        spot = pdf.Rect(place(box[:2]), place(box[2:])).normalize()
        mark = page.add_rect_annot(frame)
        mark.set_colors(stroke=(.85, .35, 0))
        mark.set_border(width=1.2)
        about = dict(title="GlyphEdit", content=f"{words} (printed: {e['original']})")
        mark.set_info(**about)
        mark.update()
        # Join the note to its text, from the nearest points of both.
        near = lambda a0, a1, b0, b1: ((a1, b0) if a1 < b0 else (a0, b1) if b1 < a0 else
                                       ((max(a0, b0) + min(a1, b1)) / 2,) * 2)
        (ax, bx), (ay, by) = near(x0, x1, box[0], box[2]), near(y0, y1, box[1], box[3])
        if np.hypot(bx - ax, by - ay) > 1:
            leader = page.add_line_annot(place((ax, ay)), place((bx, by)))
            leader.set_colors(stroke=(.85, .35, 0))
            leader.set_border(width=.8)
            leader.update()
        if _latin(words):
            note = page.add_freetext_annot(spot, words, fontsize=size, fontname="helv",
                                           text_color=(.35, .1, 0), fill_color=(1, .95, .6),
                                           rotate=page.rotation)
            note.set_info(title="GlyphEdit")   # Its contents are the words shown
            note.update()
        else:                                  # Annotations have no fonts for other scripts
            page.draw_rect(spot, color=(.85, .35, 0), fill=(1, .95, .6), width=.6)
            page.insert_htmlbox(spot, f'<p style="font-size:{size}px;color:#591a00;margin:0 3px">'
                                      f"{escape(words)}</p>", rotate=page.rotation)


def _pdf(doc, label, record, searchable=False):
    if doc.meta["kind"] == "pdf" or (doc.objects.edits() and
                                     not (doc.folder / "alpha.png").exists()):
        out = pdf.open(stream=doc.objects.base(), filetype="pdf")
        touched = sorted({e["page"] for e in (*doc.edits(), *doc.objects.edits().values())})
        for n in touched:                      # Only the changed parts of a page are replaced
            doc.objects.compose(out, n, {**doc.objects.edits(n), **_text_patches(doc, n)},
                                note(doc, n) if label else None)
    else:
        out = pdf.open()
        info = doc.page(0)
        # Without a stated resolution, use 144 dpi but at least the length of an A4 page.
        scale = 72 / info["dpi"] if info["dpi"] else \
            max(842, max(info["width"], info["height"]) / 2) / max(info["width"], info["height"])
        new = out.new_page(width=info["width"] * scale, height=info["height"] * scale)
        new.insert_image(new.rect, stream=_png(doc, 0, label, record, False), keep_proportion=False)
    if doc.meta["kind"] == "pdf":
        out = _reword(doc, out)
    for n in range(len(out)):
        if searchable and doc.page(n)["mode"] == "image":
            _text_layer(doc, out[n], n)
        _annotate(doc, out[n], n)
    out.set_metadata({**{k: v for k, v in (out.metadata or {}).items()
                         if k in ("title", "author", "subject", "keywords", "creationDate") and v},
                      "producer": TOOL, "creator": TOOL})
    out.set_xml_metadata(xmp(record).decode())
    if "provenance.json" in out.embfile_names():
        out.embfile_del("provenance.json")
    out.embfile_add("provenance.json", json.dumps(record, ensure_ascii=False, indent=1).encode(),
                    desc="GlyphEdit edit record")
    return out.tobytes(garbage=3, deflate=True)
