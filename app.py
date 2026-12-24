import base64
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

import service
from engine import require
from ocr import registry
from ocr.api import install
from ocr.catalog import catalog
from service import LIMIT

ROOT = Path(__file__).parent
EDITOR = ROOT / "frontend" / "dist"


def warm_up():
    """Prepare fonts and text recognition so the first page opens faster."""
    catalog.ensure()
    load = getattr(registry.get("ocr"), "load", None)
    if load:
        load()


@asynccontextmanager
async def lifespan(_):
    threading.Thread(target=warm_up, daemon=True).start()
    yield


app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])


@app.middleware("http")
async def local(request, call_next):
    if request.method not in ("GET", "HEAD") and request.headers.get("x-glyphedit") != "1":
        return Response(status_code=403)
    response = await call_next(request)
    response.headers.setdefault("Cache-Control", "no-store")
    response.headers["X-Content-Type-Options"] = "nosniff"
    if not request.url.path.startswith("/classic") and EDITOR.is_dir():
        # The editor loads nothing from outside this computer.
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; font-src 'self' data: blob:; "
            "style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'")
        return response
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
        # Text recognition loads its program and language data from jsDelivr.
        "script-src 'self' 'wasm-unsafe-eval' https://cdn.jsdelivr.net; "
        "connect-src 'self' data: blob: https://cdn.jsdelivr.net; worker-src 'self' blob:; "
        "object-src 'none'; frame-ancestors 'none'")
    return response


@app.get("/sample")
def sample():
    return Response(service.sample(), media_type="application/pdf")


@app.post("/convert")
async def convert(request: Request):
    try:
        require(0 < int(request.headers.get("content-length", 0)) <= LIMIT,
                "Choose a file under 20 MB.")
        return Response(service.convert(await request.body()), media_type="application/pdf")
    except ValueError as exc:
        return Response(str(exc), status_code=422)
    except Exception:
        return Response("Unable to read this image.", status_code=422)


@app.post("/page/{number}")
async def process(request: Request, number: int, target: int | None = None,
                  scan: bool = False):
    try:
        require(0 < int(request.headers.get("content-length", 0)) <= LIMIT,
                "Choose a file under 20 MB.")
        data = await request.body()
        if scan:
            value = base64.b64decode(request.headers["x-replacement"]).decode()
            return Response(service.edit_image(data, number, value), media_type="application/pdf")
        if target is not None:
            value = base64.b64decode(request.headers["x-replacement"]).decode()
            return Response(service.edit(data, number, target, value),
                            media_type="application/pdf")
        return service.view(data, number)
    except ValueError as exc:
        return Response(str(exc), status_code=422)
    except Exception:
        return Response("Unable to read or verify this PDF.", status_code=422)


install(app)


@app.get("/classic")
def classic():
    return RedirectResponse("/classic/")


app.mount("/classic", StaticFiles(directory=ROOT / "web", html=True))
app.mount("/", StaticFiles(directory=EDITOR if EDITOR.is_dir() else ROOT / "web", html=True))
