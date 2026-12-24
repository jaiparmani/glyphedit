import base64
from io import BytesIO
from pathlib import Path

import pymupdf as pdf
from fastapi import FastAPI, Request, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from engine import change, index, open_pdf, render, require

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
LIMIT = 20 * 1024 * 1024


@app.middleware("http")
async def local(request, call_next):
    if request.method == "POST" and request.headers.get("x-glyphedit") != "1":
        return Response(status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
        "object-src 'none'; frame-ancestors 'none'")
    return response


@app.get("/sample")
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
    return Response(doc.tobytes(), media_type="application/pdf")


@app.post("/page/{number}")
async def process(request: Request, number: int, target: int | None = None):
    try:
        require(0 < int(request.headers.get("content-length", 0)) <= LIMIT,
                "Choose a file under 20 MB.")
        data = await request.body()
        if target is not None:
            value = base64.b64decode(request.headers["x-replacement"]).decode()
            result = change(data, number, target, value)
            require(len(result) <= LIMIT, "Result exceeds 20 MB.")
            return Response(result, media_type="application/pdf")
        doc, page = open_pdf(data, number)
        image = BytesIO()
        render(page).save(image, "PNG")
        try:
            spans = index(data, page)[1]
            note = "" if spans else "No editable text found. Scans need OCR."
        except ValueError as exc:
            spans, note = [], str(exc)
        except Exception:
            spans, note = [], "This page uses an unsupported PDF structure."
        return dict(pages=len(doc), width=page.rect.width, height=page.rect.height,
                    image=base64.b64encode(image.getvalue()).decode(), spans=spans, note=note)
    except ValueError as exc:
        return Response(str(exc), status_code=422)
    except Exception:
        return Response("Unable to read or verify this PDF.", status_code=422)


app.mount("/", StaticFiles(directory=Path(__file__).parent / "web", html=True))
