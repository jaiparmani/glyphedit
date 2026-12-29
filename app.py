import base64
import hashlib
import hmac
import os
import secrets
import threading
import time
import shutil
import uuid
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import parse_qs

from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

import service
from engine import require
from ocr import journal, registry
from ocr.api import install
from ocr.catalog import DATA, catalog
from ocr.documents import store
from ocr.engines.onnx import give_back
from service import LIMIT

ROOT = Path(__file__).parent
EDITOR = ROOT / "frontend" / "dist"


STATE = dict(fonts="starting", recognition="starting")


def warm_up():
    """Prepare fonts and text recognition so the first page opens faster."""
    def recognition():
        load = getattr(registry.get("ocr"), "load", None)
        if load:
            load()
    for part, work in (("fonts", catalog.ensure), ("recognition", recognition)):
        began = time.monotonic()
        try:
            work()
        except Exception as exc:
            STATE[part] = "failed"
            journal.event("start", 40, part=part, **journal.trace(exc))
            raise
        STATE[part] = "ready"
        journal.event("start", part=part, seconds=round(time.monotonic() - began, 1))


def _start():
    removed = store.tidy()
    if removed:
        journal.event("tidy", removed=removed)
    try:
        warm_up()
    except Exception:                          # Already logged; /api/ready reports it
        pass


@asynccontextmanager
async def lifespan(_):
    journal.start()
    threading.Thread(target=_start, daemon=True).start()
    yield


app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
# Hosted mode is explicitly opt-in; local development stays loopback-only.
HOSTED = os.environ.get("GLYPHEDIT_HOSTED") == "1"
HOSTS = ["localhost", "127.0.0.1", "testserver"]
PASSWORD = b""
SESSION_KEY = secrets.token_bytes(32)
SESSION_COOKIE = "__Host-glyphedit"
SESSION_SECONDS = 12 * 60 * 60
LOGIN_WINDOW = 5 * 60
LOGIN_ATTEMPTS = 5
FAILED_LOGINS = deque()
LOGIN_LOCK = threading.Lock()
if HOSTED:
    PASSWORD = os.environ.get("GLYPHEDIT_PASSWORD", "").encode()
    allow_short = os.environ.get("GLYPHEDIT_ALLOW_WEAK_PASSWORD") == "1"
    if not PASSWORD or (len(PASSWORD) < 16 and not allow_short):
        raise RuntimeError("Set GLYPHEDIT_PASSWORD to a strong password of at least 16 characters.")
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


def session_valid(request: Request) -> bool:
    token = request.cookies.get(SESSION_COOKIE, "")
    try:
        if len(token) > 160:
            return False
        expires, nonce, signature = token.split(".")
        payload = f"{expires}.{nonce}".encode()
        expected = hmac.new(SESSION_KEY, payload, hashlib.sha256).hexdigest()
        return hmac.compare_digest(signature.encode(), expected.encode()) and int(expires) > time.time()
    except (ValueError, OverflowError):
        return False


def login_page(message: str = "", status: int = 200):
    # All messages are server-defined constants, never user input.
    return HTMLResponse("""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GlyphEdit OCR Studio</title>
<style>
*{box-sizing:border-box}body{margin:0;min-height:100vh;display:grid;place-items:center;
padding:24px;background:#f4f5f8;color:#172033;font:16px system-ui,sans-serif}
main{width:100%;max-width:380px;background:white;border:1px solid #e0e4ec;
border-radius:18px;padding:28px;box-shadow:0 12px 40px #18243b12}
h1{font-size:24px;margin:0 0 8px}p{color:#51607a;margin:0 0 24px}
label{display:block;font-weight:600;margin-bottom:8px}
input,button{width:100%;font:inherit;padding:14px;border-radius:10px}
input{border:1px solid #aeb8c8;margin-bottom:14px}
button{border:0;background:#263e72;color:white;font-weight:650;cursor:pointer}
.error{color:#a42525;margin-top:14px;margin-bottom:0}
</style></head><body><main><h1>GlyphEdit OCR Studio</h1>
<p>Enter your password to continue.</p>
<form method="post" action="/login">
<label for="password">Password</label>
<input id="password" name="password" type="password" autocomplete="current-password" required maxlength="256">
<button type="submit">Unlock</button>
""" + (f'<p class="error" role="alert">{message}</p>' if message else "") +
    """</form></main></body></html>""", status_code=status)


@app.get("/login")
async def login_get(request: Request):
    if not HOSTED or session_valid(request):
        return RedirectResponse("/", status_code=303)
    return login_page()


@app.post("/login")
async def login_post(request: Request):
    if not HOSTED:
        return RedirectResponse("/", status_code=303)
    # Only same-origin browser forms can create a session.
    host = request.headers.get("host", "")
    origin = request.headers.get("origin")
    if ((origin is not None and origin != f"https://{host}") or
            request.headers.get("sec-fetch-site") == "cross-site"):
        return login_page("Request not allowed.", 403)
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/x-www-form-urlencoded":
        return login_page("Invalid request.", 400)
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > 2048:
            return login_page("Invalid request.", 400)
    try:
        submitted = parse_qs(data.decode("utf-8"), max_num_fields=2).get("password", [""])[0].encode()
    except (ValueError, UnicodeError):
        return login_page("Invalid request.", 400)
    # One bounded, instance-wide limiter also blocks distributed guessing.
    with LOGIN_LOCK:
        now = time.monotonic()
        while FAILED_LOGINS and now - FAILED_LOGINS[0] >= LOGIN_WINDOW:
            FAILED_LOGINS.popleft()
        if len(FAILED_LOGINS) >= LOGIN_ATTEMPTS:
            response = login_page("Too many attempts. Try again in five minutes.", 429)
            response.headers["Retry-After"] = str(max(1, int(LOGIN_WINDOW - (now - FAILED_LOGINS[0])) + 1))
            return response
        if not secrets.compare_digest(submitted, PASSWORD):
            FAILED_LOGINS.append(now)
            return login_page("Incorrect password.", 401)
        FAILED_LOGINS.clear()
    payload = f"{int(time.time()) + SESSION_SECONDS}.{secrets.token_urlsafe(24)}"
    signature = hmac.new(SESSION_KEY, payload.encode(), hashlib.sha256).hexdigest()
    response = RedirectResponse("/", status_code=303)
    response.set_cookie(SESSION_COOKIE, f"{payload}.{signature}", max_age=SESSION_SECONDS,
                        secure=True, httponly=True, samesite="strict", path="/")
    return response


async def _answer(request, call_next):
    """Run a request, log it under an id, and turn a crash into an answer people can act on."""
    number, began = uuid.uuid4().hex[:10], time.monotonic()
    failure = {}
    try:
        response = await call_next(request)
    except Exception as exc:
        failure = journal.trace(exc)
        response = JSONResponse(dict(
            detail="GlyphEdit could not finish that. Your saved edits are safe. Try again, and if it "
                   f"keeps happening report code {number}.", request_id=number), status_code=500)
    response.headers["X-Request-Id"] = number
    if HOSTED and (request.method != "GET" or request.url.path.endswith("/typography")):
        give_back()                            # These build large pictures, and small servers run out
    if request.url.path.startswith("/api/") or failure:
        # The route's pattern, so that no document id or text reaches the log.
        route = getattr(request.scope.get("route"), "path", "unknown")
        code = response.status_code
        journal.event("request", 40 if code >= 500 else 30 if code >= 400 else 20, id=number,
                      method=request.method, route=route, status=code,
                      ms=round((time.monotonic() - began) * 1000), **failure)
    return response


@app.get("/api/ready")
def ready():
    """Whether documents can be opened, read and edited right now."""
    try:
        DATA.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(DATA).free
        storage = "ready" if free > 200e6 and os.access(DATA, os.W_OK) else "failed"
    except OSError:
        storage = "failed"
    checks = dict(STATE, storage=storage)
    good = all(v == "ready" for v in checks.values())
    return JSONResponse(dict(ready=good, checks=checks), status_code=200 if good else 503,
                        headers={} if good else {"Retry-After": "5"})


@app.middleware("http")
async def local(request, call_next):
    public_login = request.url.path == "/login" and request.method in ("GET", "POST")
    public_health = request.url.path == "/healthz" and request.method in ("GET", "HEAD")
    if HOSTED and not (public_login or public_health or session_valid(request)):
        if request.method in ("GET", "HEAD") and (
                request.url.path in ("/", "/classic", "/classic/")
                or request.headers.get("sec-fetch-mode") == "navigate"):
            response = RedirectResponse("/login", status_code=303)
        else:
            response = Response("Authentication required.", status_code=401)
    elif request.method not in ("GET", "HEAD") and request.headers.get("x-glyphedit") != "1" and not (HOSTED and public_login):
        response = Response(status_code=403)
    else:
        response = await _answer(request, call_next)
    response.headers.setdefault("Cache-Control", "no-store")
    response.headers["X-Content-Type-Options"] = "nosniff"
    if HOSTED:
        response.headers["Referrer-Policy"] = "no-referrer"
    if public_login:
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; "
            "base-uri 'none'; frame-ancestors 'none'")
        return response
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


if not HOSTED:                                 # Its promises are about the version people run themselves
    app.mount("/showcase", StaticFiles(directory=ROOT / "showcase" / "site", html=True))
app.mount("/classic", StaticFiles(directory=ROOT / "web", html=True))
app.mount("/", StaticFiles(directory=EDITOR if EDITOR.is_dir() else ROOT / "web", html=True))
