"""Approximate edits to text inside images. Every edited page is labeled."""
import json
from io import BytesIO
from math import ceil, floor

import pymupdf as pdf
from PIL import Image, ImageChops, ImageDraw, ImageOps, UnidentifiedImageError

from engine import LABEL, open_pdf, preview_scale, render, require

FONTS = {"sans": "helv", "serif": "tiro", "mono": "cour"}


def image_to_pdf(data):
    """Place a JPG or PNG on a single page of the same shape."""
    try:
        image = Image.open(BytesIO(data), formats=("JPEG", "PNG"))
    except UnidentifiedImageError:
        raise ValueError("Choose a PDF, JPG or PNG file.") from None
    require(image.width * image.height <= 50_000_000, "Choose an image under 50 megapixels.")
    kind, turned = image.format, image.getexif().get(274, 1) != 1
    try:
        image.load()
    except (OSError, SyntaxError):
        raise ValueError("This image is damaged or incomplete.") from None
    if turned:
        image = ImageOps.exif_transpose(image)
    if kind == "PNG":
        # Show transparent areas as white paper.
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")
    if turned or kind == "PNG":
        out = BytesIO()
        image.save(out, kind, **({"quality": 95} if kind == "JPEG" else {}))
        data = out.getvalue()
    # 144 dpi, but at least as long as an A4 page so the text stays usable.
    scale = max(842, max(image.size) / 2) / max(image.size)
    doc = pdf.open()
    page = doc.new_page(width=image.width * scale, height=image.height * scale)
    require(min(page.rect.width, page.rect.height) >= 40, "This image is too narrow.")
    page.insert_image(page.rect, stream=data, keep_proportion=False)
    return doc.tobytes()


def median(pixels):
    return tuple(sorted(channel)[len(channel) // 2] for channel in zip(*pixels))


def distance(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def pixels(image, box):
    raw = image.crop(box).tobytes()
    return list(zip(raw[::3], raw[1::3], raw[2::3]))


def change_image(data, number, request):
    """Cover one recognized word and draw its replacement in a standard font."""
    edit = json.loads(request)
    old, value, name = edit["text"], edit["value"], FONTS.get(edit["font"])
    require(name, "Choose a font style.")
    require(value.strip() and value.isprintable() and len(value) <= 200,
            "Enter one printable line of up to 200 characters.")
    require(all(ord(c) < 256 for c in value), "Image text supports Latin characters only.")
    doc, page = open_pdf(data, number)
    require(not page.rotation, "Rotated pages are view-only.")
    require(doc.get_sigflags() <= 0, "Signature fields detected. Editing disabled.")
    require(len(edit["box"]) == 4, "Select a word.")
    box = pdf.Rect(edit["box"])
    require(not box.is_empty and page.rect.contains(box), "Select a word inside the page.")

    # Match the size and baseline by comparing the word with the font's own outlines.
    font = pdf.Font(name)
    shapes = [font.glyph_bbox(ord(c)) for c in old if not c.isspace() and font.has_glyph(ord(c))]
    low = min((s.y0 for s in shapes), default=0)
    high = max((s.y1 for s in shapes), default=.7)
    require(high - low > .2, "This mark is too small to edit.")
    size = box.height / (high - low)
    baseline = box.y1 + low * size
    cover = box | (box.x0, baseline - size * .75, box.x0 + font.text_length(value, size), baseline)
    if any(c in "gjpqy,;()[]{}@/|QJ$" for c in value):
        cover.y1 = max(cover.y1, baseline + size * .23)
    require(page.rect.contains(cover), "Text would leave the page.")

    before, scale = render(page), preview_scale(page)

    def area(rect, pad=0):
        return (max(0, floor(rect.x0 * scale) - pad), max(0, floor(rect.y0 * scale) - pad),
                min(before.width, ceil(rect.x1 * scale) + pad),
                min(before.height, ceil(rect.y1 * scale) + pad))

    inside = pixels(before, area(box))
    left, top, right, bottom = area(box, 3)
    edge = (pixels(before, (left, top, right, top + 2)) +
            pixels(before, (left, bottom - 2, right, bottom)))
    paper = median(edge)
    inside.sort(key=lambda p: distance(p, paper))
    ink = median(inside[-max(1, len(inside) // 20):])
    require(distance(ink, paper) > 40, "Could not separate the text from its background.")
    if cover.x1 > box.x1 + 1 / scale:
        extra = pixels(before, area(pdf.Rect(box.x1 + 2 / scale, cover.y0, cover.x1, cover.y1)))
        busy = sum(distance(p, paper) > 60 for p in extra)
        require(busy <= len(extra) * .01, "Text would overlap nearby content.")

    page.wrap_contents()
    page.draw_rect(cover + (-1 / scale, -1 / scale, 1 / scale, 1 / scale),
                   color=None, fill=tuple(c / 255 for c in paper))
    page.insert_text((box.x0, baseline), value, fontname=name, fontsize=size,
                     color=tuple(c / 255 for c in ink))
    note = max(7, page.rect.height * .009)
    # Shrink the label on narrow pages so all of it is visible.
    note = min(note, page.rect.width / (pdf.get_text_length(LABEL, "helv", 1) + 2))
    strip = pdf.Rect(0, page.rect.height - note * 1.6, page.rect.width, page.rect.height)
    require(not cover.intersects(strip), "This area is reserved for the edit label.")
    if LABEL not in page.get_text():
        page.draw_rect(strip, color=None, fill=(1, 1, 1))
        page.insert_text((note, page.rect.height - note * .5), LABEL,
                         fontname="helv", fontsize=note, color=(.3, .3, .3))
    result = doc.tobytes(garbage=1, deflate=True)

    updated = open_pdf(result, number)[1]
    text = updated.get_text()
    require(value.strip() in text and LABEL in text, "Could not verify the replacement.")
    diff = ImageChops.difference(before, render(updated))
    draw = ImageDraw.Draw(diff)
    draw.rectangle(area(cover, 4), fill=0)
    draw.rectangle(area(strip, 2), fill=0)
    require(not diff.getbbox(), "Unexpected differences outside the edited area.")
    return result
