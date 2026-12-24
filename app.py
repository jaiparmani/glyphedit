import base64
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

import service
from engine import require
from service import LIMIT

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])


@app.middleware("http")
async def local(request, call_next):
    if request.method == "POST" and request.headers.get("x-glyphedit") != "1":
        return Response(status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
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


app.mount("/", StaticFiles(directory=Path(__file__).parent / "web", html=True))
