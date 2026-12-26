"""Export pages at their original size, with a record of what was changed."""
import hashlib
import json
from io import BytesIO
from xml.sax.saxutils import escape

import numpy as np
import pymupdf as pdf
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from engine import LABEL
from objects.pages import LABEL as IMAGE_LABEL

from objects import assets
from objects.model import FULL

from . import registry
from .catalog import BUNDLED
from .documents import Blocked, now, png

TOOL = "GlyphEdit 2"
HUMAN_EDITS = "http://cv.iptc.org/newscodes/digitalsourcetype/humanEdits"


def provenance(doc, page=None):
    """What the source was, which tools were used and every change that is in effect."""
    m = doc.meta
    active = m["snapshots"][:m["cursor"] + 1]
    changes = [dict(page=e["page"] + 1, before=e["original_text"], after=e["text"],
                    font=e["font"], box=e["quad"], time=e["time"], method="image")
               for e in doc.edits(page)]
    changes += doc.objects.changes(page)
    changes += [dict(page=s["page"] + 1, before=s["exact"][0], after=s["exact"][1],
                     time=s["time"], method="original PDF font")
                for s in active if "exact" in s and page in (None, s["page"])]
    return dict(
        tool=TOOL, exported=now(), edited=bool(changes),
        statement=_statement(changes),
        digital_source_type=HUMAN_EDITS if changes else None,
        source=dict(name=m["name"], format=m["format"], sha256=m["sha256"], opened=m["created"]),
        engines=registry.names(), changes=changes,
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


def _page(doc, n, label):
    image = Image.fromarray(np.asarray(doc.current(n)))
    return stamp(image, note(doc, n)) if label and (doc.edits(n) or doc.objects.edits(n)) else image


def export(doc, kind, page, quality, label):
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
        return _pdf(doc, label, record), "application/pdf", stem + ".pdf"


def _options(doc, page):
    options = {}
    dpi, profile = doc.page(page)["dpi"], doc.folder / "profile.icc"
    if dpi:
        options["dpi"] = (dpi, dpi)
    if profile.exists():
        options["icc_profile"] = profile.read_bytes()
    return options


def _png(doc, page, label, record, metadata=True):
    image = _page(doc, page, label)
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
    image = _page(doc, page, label)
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


def _write_note(page, message):
    """The visible label, as real text in the bottom right corner."""
    w, h = page.rect.width, page.rect.height
    size = max(4, min(8, w * .014))
    wide = pdf.get_text_length(message, fontname="helv", fontsize=size)
    if wide > w * .94:
        size, wide = size * w * .94 / wide, w * .94
    box = pdf.Rect(w - wide - size, h - 1.9 * size, w, h)
    page.draw_rect(box * page.derotation_matrix, color=None, fill=(1, 1, 1), fill_opacity=.88)
    page.insert_text(pdf.Point(box.x0 + size / 2, h - .6 * size) * page.derotation_matrix, message,
                     fontname="helv", fontsize=size, color=(.2, .2, .2), rotate=page.rotation)


def _pdf(doc, label, record):
    if doc.meta["kind"] == "pdf" or (doc.objects.edits() and
                                     not (doc.folder / "alpha.png").exists()):
        out = pdf.open(stream=doc.objects.base(), filetype="pdf")
        touched = sorted({e["page"] for e in (*doc.edits(), *doc.objects.edits().values())})
        for n in touched:                      # Only the changed parts of a page are replaced
            doc.objects.compose(out, n, {**doc.objects.edits(n), **_text_patches(doc, n)})
            if label:
                _write_note(out[n], note(doc, n))
    else:
        out = pdf.open()
        info = doc.page(0)
        # Without a stated resolution, use 144 dpi but at least the length of an A4 page.
        scale = 72 / info["dpi"] if info["dpi"] else \
            max(842, max(info["width"], info["height"]) / 2) / max(info["width"], info["height"])
        new = out.new_page(width=info["width"] * scale, height=info["height"] * scale)
        new.insert_image(new.rect, stream=_png(doc, 0, label, record, False), keep_proportion=False)
    out.set_metadata({**{k: v for k, v in (out.metadata or {}).items()
                         if k in ("title", "author", "subject", "keywords", "creationDate") and v},
                      "producer": TOOL, "creator": TOOL})
    out.set_xml_metadata(xmp(record).decode())
    if "provenance.json" in out.embfile_names():
        out.embfile_del("provenance.json")
    out.embfile_add("provenance.json", json.dumps(record, ensure_ascii=False, indent=1).encode(),
                    desc="GlyphEdit edit record")
    return out.tobytes(garbage=3, deflate=True)
