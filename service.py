"""Operations shared by the local server and the browser build."""
import base64
import json
from io import BytesIO

import pymupdf as pdf

from engine import change, index, open_pdf, render, require
from rebuild import rebuild
from scan import change_image, image_to_pdf

LIMIT = 20 * 1024 * 1024


def sample():
    doc = pdf.open()
    page = doc.new_page(width=520, height=640)
    ink = (.10, .15, .26)
    page.draw_rect((0, 0, 520, 280), fill=(.89, .94, .98), color=None)
    page.draw_circle((412, 102), 58, fill=(1, .46, .27), color=None)
    page.draw_line((36, 102), (484, 102), color=ink, width=1)
    for y, font, size, value in [
        (52, "hebo", 10, "FIELD NOTES     /     01"),
        (190, "tiro", 52, "Hello, Mumbai!"),
        (239, "helv", 15, "A morning by the sea"),
        (340, "hebo", 12, "THE ITINERARY"),
        (390, "tiro", 22, "Walk along the promenade"),
        (427, "tiro", 22, "Stop for coffee in Bandra"),
        (464, "tiro", 22, "Browse the bookshops"),
        (600, "helv", 10, "WEEKEND EDITION     /     DECEMBER")]:
        page.insert_text((36, y), value, fontname=font, fontsize=size, color=ink)
    return doc.tobytes()


def edit(data, number, target, value, font=None, kerns=None):
    result = change(data, number, target, value, font, kerns)
    require(len(result) <= LIMIT, "Result exceeds 20 MB.")
    return result


def convert(data):
    result = image_to_pdf(data)
    require(len(result) <= LIMIT, "This image is too large. Try a smaller copy.")
    return result


def edit_image(data, number, request):
    words = json.loads(request).get("words")
    result = (change_image(data, number, request) if words is None
              else rebuild(data, number, words))
    require(len(result) <= LIMIT, "Result exceeds 20 MB.")
    return result


def spans(data, number):
    """Editable text of a page without drawing it. Returns (spans, note, width, height)."""
    _, page = open_pdf(data, number)
    width, height = page.rect.width, page.rect.height
    matrix = page.rotation_matrix
    page.set_rotation(0)
    try:
        found = [dict(id=s["id"], text=s["text"], font=s["font"], size=s["size"],
                      box=list(pdf.Rect(s["box"]) * matrix)) for s in index(data, page)[1]]
        note = "" if found else "No editable text found. Scans need OCR."
    except ValueError as exc:
        found, note = [], str(exc)
    except Exception:
        found, note = [], "This page uses an unsupported PDF structure."
    return found, note, width, height


def view(data, number):
    doc, page = open_pdf(data, number)
    image = BytesIO()
    render(page).save(image, "PNG")
    turn = page.rotation
    found, note, width, height = spans(data, number)
    page.set_rotation(0)
    return dict(pages=len(doc), width=width, height=height,
                image=base64.b64encode(image.getvalue()).decode(), spans=found, note=note,
                images=bool(page.get_images()) and not turn)
