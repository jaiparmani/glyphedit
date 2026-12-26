"""Sample PDFs for picture editing, built from scratch so their contents are known."""
from io import BytesIO

import numpy as np
import pymupdf as pdf
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def photo(w=600, h=400, seed=1):
    """A picture with many tones: sky, sun and hills."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w] / [[[h]], [[w]]]
    a, b = rng.uniform(60, 200, 3), rng.uniform(120, 250, 3)
    out = a + (b - a) * y[..., None]
    for k in range(4):
        line = .45 + .13 * k + .06 * np.sin(x * (5 + 3 * k) + seed + k)
        out[y > line] = rng.uniform(20, 170, 3) * (1 - .1 * k)
    sun = (x - .72) ** 2 * (w / h) ** 2 + (y - .22) ** 2 < .012
    out[sun] = 250, 225, 120
    out += rng.normal(0, 7, (h, w, 1))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def flat(colour, w=300, h=200):
    """A plain picture with a pink corner mark, to show its orientation."""
    image = Image.new("RGB", (w, h), colour)
    ImageDraw.Draw(image).rectangle((0, 0, w // 4, h // 4), fill=(255, 150, 200))
    return image


def logo(w=300, h=300):
    image = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((10, 10, w - 10, h - 10), fill=(200, 30, 60, 255))
    draw.rectangle((w * .4, h * .2, w * .6, h * .8), fill=(255, 255, 255, 128))
    return image


def data(image, kind="PNG", **options):
    out = BytesIO()
    image.save(out, kind, **options)
    return out.getvalue()


def words(page, x, y, text="Unrelated words stay exactly as they were", size=12):
    page.insert_text((x, y), text, fontname="tiro", fontsize=size)


def single():
    doc = pdf.open()
    page = doc.new_page()
    words(page, 60, 60, "A page with one picture", 20)
    page.draw_rect((60, 80, 535, 82), fill=(.8, .1, .1), color=None)
    page.insert_image((100, 120, 400, 320), stream=data(photo(), "JPEG", quality=92))
    words(page, 60, 380)
    return doc.tobytes()


def several():
    doc = pdf.open()
    page = doc.new_page()
    words(page, 60, 60, "Several pictures", 20)
    page.insert_image((60, 100, 260, 233), stream=data(flat("navy")))
    page.insert_image((300, 100, 500, 233), stream=data(flat("green")))
    page.insert_image((200, 200, 400, 333), stream=data(flat("orange")))   # Overlaps both
    words(page, 60, 400)
    return doc.tobytes()


def repeated():
    doc = pdf.open()
    first = doc.new_page()
    ref = first.insert_image((60, 60, 160, 127), stream=data(flat("purple")))
    first.insert_image((300, 60, 500, 193), xref=ref)
    words(first, 60, 300)
    second = doc.new_page()
    second.insert_image((100, 400, 250, 500), xref=ref)
    words(second, 60, 300, "Second page")
    return doc.tobytes()


def transparent():
    doc = pdf.open()
    page = doc.new_page()
    page.draw_rect((50, 50, 350, 350), fill=(.6, .8, 1), color=None)
    page.insert_image((100, 100, 300, 300), stream=data(logo()))
    words(page, 60, 400)
    return doc.tobytes()


def _raw(doc, page, body, extra=""):
    ref = doc.get_new_xref()
    doc.update_object(ref, "<<>>")
    doc.update_stream(ref, body.encode())
    page.set_contents(ref)
    if extra:
        doc.xref_set_key(page.xref, "Resources", extra)


def _image(doc, image):
    """An image object, without drawing it."""
    page = doc.new_page()
    ref = page.insert_image((0, 0, 10, 10), stream=data(image))
    doc.delete_page(-1)
    return ref


def rotated():
    """Turned 30 degrees, on a page that is itself turned and has an offset crop box."""
    doc = pdf.open()
    ref = _image(doc, flat("teal"))
    page = doc.new_page(width=600, height=800)
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    m = f"{210*c:.3f} {210*s:.3f} {-140*s:.3f} {140*c:.3f} 250 300"
    _raw(doc, page, f"q {m} cm /P Do Q q 1 0 0 rg 60 60 80 20 re f Q",
         f"<</XObject<</P {ref} 0 R>>>>")
    page.set_cropbox(pdf.Rect(20, 30, 580, 770))
    page.set_rotation(90)
    return doc.tobytes()


def offset():
    """A page whose coordinates do not start at zero and use a unit of two points."""
    doc = pdf.open()
    ref = _image(doc, flat("teal"))
    page = doc.new_page(width=300, height=400)
    _raw(doc, page, "q 150 0 0 100 -20 230 cm /P Do Q 1 0 0 rg -80 120 60 20 re f",
         f"<</XObject<</P {ref} 0 R>>>>")
    doc.xref_set_key(page.xref, "MediaBox", "[-100 100 200 500]")
    doc.xref_set_key(page.xref, "CropBox", "[-90 110 180 480]")
    doc.xref_set_key(page.xref, "UserUnit", "2")
    return doc.tobytes()


def clipped():
    """One picture cut to a rectangle, one to a circle, drawn bottom-up like many exporters."""
    doc = pdf.open()
    ref = _image(doc, flat("crimson"))
    page = doc.new_page(width=600, height=800)
    k = 60 * .5523
    circle = (f"460 600 m 460 {600+k} {400+k} 660 400 660 c {400-k} 660 340 {600+k} 340 600 c "
              f"340 {600-k} {400-k} 540 400 540 c {400+k} 540 460 {600-k} 460 600 c h W n")
    _raw(doc, page, "0.5 0 0 0.5 0 0 cm 2 0 0 2 0 0 cm "      # State set without saving
         "q 60 500 150 100 re W n q 300 0 0 200 60 450 cm /P Do Q Q "
         f"q {circle} 180 0 0 -120 310 660 cm /P Do Q "
         "0 0 1 rg 60 60 100 30 re f", f"<</XObject<</P {ref} 0 R>>>>")
    return doc.tobytes()


def nested():
    """A picture two forms deep. The outer form is drawn twice."""
    doc = pdf.open()
    ref = _image(doc, flat("olive"))

    def form(body, box, resources, more=""):
        x = doc.get_new_xref()
        doc.update_object(x, f"<</Type/XObject/Subtype/Form/BBox[{box}]{more}"
                             f"/Resources<<{resources}>>>>")
        doc.update_stream(x, body.encode())
        return x
    font = doc.get_new_xref()
    doc.update_object(font, "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>")
    inner = form("0.9 g 0 0 120 90 re f q 100 0 0 66 10 12 cm /P Do Q", "0 0 120 90",
                 f"/XObject<</P {ref} 0 R>>")
    outer = form("BT /F 14 Tf 5 125 Td (Card) Tj ET q 1 0 0 1 20 10 cm /P Do Q", "0 0 160 150",
                 f"/XObject<</P {inner} 0 R>>/Font<</F {font} 0 R>>")
    page = doc.new_page(width=600, height=800)
    _raw(doc, page, "q 1.5 0 0 1.5 60 500 cm /P Do Q q 1.5 0 0 1.5 330 500 cm /P Do Q "
         "BT /F 18 Tf 60 400 Td (Page text) Tj ET",
         f"<</XObject<</P {outer} 0 R>>/Font<</F {font} 0 R>>>>")
    return doc.tobytes()


def inline():
    doc = pdf.open()
    page = doc.new_page(width=300, height=300)
    pixels = "".join("ff0000" if (i + i // 4) % 2 else "0000ff" for i in range(16))
    _raw(doc, page, "q 100 0 0 100 50 150 cm BI /W 4 /H 4 /CS /RGB /BPC 8 /F /AHx ID "
         f"{pixels}> EI Q 0 0.5 0 rg 50 50 40 40 re f")
    return doc.tobytes()


def scan_image(turn=0.0, seed=3):
    """A scanned magazine page: text, a photograph, a drawing. Returns (image, boxes, lines)."""
    from ocr.catalog import BUNDLED
    paper = Image.new("RGB", (1240, 1754), (246, 241, 228))
    draw = ImageDraw.Draw(paper)
    font = lambda name, size: ImageFont.truetype(str(BUNDLED / name), size)
    title = font("ptserif/PT_Serif-Web-Bold.ttf", 78)
    body = font("ptserif/PT_Serif-Web-Regular.ttf", 28)
    lines = []

    def write(x, y, text, face):
        draw.text((x, y), text, font=face, fill=(30, 28, 26))
        x0, y0, x1, y1 = draw.textbbox((x, y), text, font=face)
        lines.append((text, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
    write(110, 110, "Walking the Old Coast", title)
    draw.line((110, 230, 1130, 230), fill=(60, 55, 50), width=3)
    copy = ["The path begins behind the church and", "drops through gorse to the harbour,",
            "where boats still leave before dawn.", "In spring the cliffs are white with birds",
            "and the wind carries their noise inland", "as far as the first farms."]
    for i, text in enumerate(copy):
        write(110, 280 + i * 44, text, body)
        write(110, 1240 + i * 44, text, body)
    photo_box, graphic_box = (110, 600, 1130, 1180), (760, 290, 1100, 540)
    paper.paste(photo(1020, 580, seed), photo_box[:2])
    x0, y0, x1, y1 = graphic_box
    draw.rounded_rectangle(graphic_box, 24, fill=(40, 92, 140))
    draw.polygon([(x0 + 60, y1 - 40), (x0 + 170, y0 + 40), (x1 - 60, y1 - 40)], fill=(240, 180, 40))
    if turn:
        paper = paper.rotate(turn, Image.BICUBIC, fillcolor=(246, 241, 228))
    noise = np.random.default_rng(seed).normal(0, 2.5, (1754, 1240, 1))
    out = np.asarray(paper.filter(ImageFilter.GaussianBlur(.6)), float) + noise
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), (photo_box, graphic_box), lines


def scanned():
    doc = pdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(page.rect, stream=data(scan_image()[0], "JPEG", quality=90),
                      keep_proportion=False)
    return doc.tobytes()


def hybrid():
    """A scan with real text and a separate logo placed on top."""
    doc = pdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(page.rect, stream=data(scan_image()[0], "JPEG", quality=90),
                      keep_proportion=False)
    page.insert_image((480, 20, 560, 100), stream=data(logo()))
    words(page, 60, 820, "Real text placed over a scan")
    return doc.tobytes()


def sizes():
    doc = pdf.open()
    for w, h in ((200, 200), (1190, 842), (300, 2000)):
        page = doc.new_page(width=w, height=h)
        page.insert_image((20, 20, 170, 120), stream=data(flat("teal")))
        words(page, 20, 160, f"{w} by {h}")
    return doc.tobytes()


def locked(password="open sesame", allow=True):
    doc = pdf.open(stream=single(), filetype="pdf")
    rights = pdf.PDF_PERM_ACCESSIBILITY | (pdf.PDF_PERM_MODIFY if allow else 0)
    return doc.tobytes(encryption=pdf.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw="owner",
                       permissions=rights)


def large(pages=120):
    doc = pdf.open()
    pictures = [data(photo(900, 600, i), "JPEG", quality=85) for i in range(6)]
    refs = {}
    for i in range(pages):
        page = doc.new_page()
        words(page, 60, 60, f"Page {i + 1}", 20)
        box = (80, 100, 500, 380)
        k = i % 6
        if k in refs:
            page.insert_image(box, xref=refs[k])
        else:
            refs[k] = page.insert_image(box, stream=pictures[k])
        for line in range(25):
            words(page, 60, 420 + line * 14)
    return doc.tobytes()


SAMPLES = dict(single=single, several=several, repeated=repeated, transparent=transparent,
               rotated=rotated, offset=offset, clipped=clipped, nested=nested, inline=inline, scanned=scanned,
               hybrid=hybrid, sizes=sizes)
