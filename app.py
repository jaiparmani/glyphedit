import base64
import os
import secrets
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
# Hosted mode is explicitly opt-in; local development stays loopback-only.
HOSTED = os.environ.get("GLYPHEDIT_HOSTED") == "1"
HOSTS = ["localhost", "127.0.0.1", "testserver"]
EXPECTED_AUTH = b""
if HOSTED:
    password = os.environ.get("GLYPHEDIT_PASSWORD", "")
    username = os.environ.get("GLYPHEDIT_USERNAME", "glyph")
    if len(password) < 16 or ":" in username:
        raise RuntimeError("Set GLYPHEDIT_PASSWORD to a strong password of at least 16 characters.")
    EXPECTED_AUTH = base64.b64encode(f"{username}:{password}".encode())
    for hostname in (os.environ.get("GLYPHEDIT_PUBLIC_HOST"), os.environ.get("RAILWAY_PUBLIC_DOMAIN")):
        if hostname:
            HOSTS.append(hostname)
    if os.environ.get("RAILWAY_ENVIRONMENT_ID"):
        HOSTS.append("healthcheck.railway.app")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)


@app.get("/healthz")
def healthz():
    # Liveness only; test /api/health and OCR separately after deployment.
    return {"ok": True}


@app.middleware("http")
async def local(request, call_next):
    if HOSTED and not (request.url.path == "/healthz" and request.method in ("GET", "HEAD")):
        scheme, _, credential = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "basic" or not secrets.compare_digest(credential.encode(), EXPECTED_AUTH):
            return Response("Authentication required.", status_code=401, headers={
                "WWW-Authenticate": 'Basic realm="GlyphEdit", charset="UTF-8"',
                "Cache-Control": "no-store",
            })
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
