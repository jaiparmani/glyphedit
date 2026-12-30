"""Runs the GlyphEdit API inside the browser, for the static site.

The page's worker calls `handle` instead of a server. It drives the same FastAPI routes, so
both versions of the app behave alike.
"""
import importlib
import inspect
import re
import sys
from types import ModuleType, SimpleNamespace

import anyio.to_thread
import numpy as np


async def _inline(work, *args, **_):
    """Browsers give Python one thread, so blocking work simply runs in place."""
    return work(*args)

anyio.to_thread.run_sync = _inline


class Needed(BaseException):
    """A library must be loaded first. Not an Exception, so no error handler answers it."""


class Later(ModuleType):
    """Stands in for the PDF library until a file needs it. It takes 400 MB on a phone."""
    real = None

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if self.real is None:
            raise Needed(self.__name__)
        return getattr(self.real, name)


library = Later("pymupdf")
library.real = sys.modules.setdefault("pymupdf", library)
if library.real is library:
    library.real = None

from fastapi import FastAPI  # noqa: E402

from objects import assets  # noqa: E402
from ocr import api, documents, registry  # noqa: E402
from ocr.api import install  # noqa: E402
from ocr.catalog import catalog  # noqa: E402
from ocr.engines import inpaint, onnx  # noqa: E402

DETECT = 1600                                  # Longest side in pixels when looking for text
TILE = 704                                     # Seen at once. Larger parts need more memory

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
install(app)


class Unread(BaseException):
    """The page must be read first. Not an Exception, so no error handler answers it."""


class Reader:
    """Text recognition by onnxruntime-web, which can only be awaited from JavaScript."""
    name = "paddleocr-onnx-web"

    def __init__(self):
        self.image = self.lines = self.work = None
        self.characters = onnx.characters()

    def read(self, image):
        if self.lines is None or self.image is not image:
            self.image, self.lines = image, None
            raise Unread
        lines, self.lines, self.image = self.lines, None, None
        return lines

    def advance(self, output=None, shape=None):
        """Give the last model's output; get the next (model, shape, input) or None when done."""
        if output is None:
            self.work = onnx.steps(self.image, self.characters, DETECT, TILE)
            value = None
        else:
            value = np.asarray(output, np.float32).reshape(shape)
        try:
            name, data = self.work.send(value)
        except StopIteration as done:
            self.lines, self.work = done.value, None
            return None
        return name, data.shape, data.ravel()


reader = Reader()
registry.override("ocr", reader)
waiting = {}                                   # Work for a quiet moment, the newest of each kind
api.after = lambda later, work, *args: waiting.update({work.__name__: (work, args)})


def configure(small):
    """Fit into the memory of a browser tab. Phones close tabs that use more than about 1 GB."""
    global TILE
    documents.cache.size, documents.object_cache.size = (40, 20) if small else (80, 60)
    documents.model_cache.size, documents.pixel_cache.size = (8, 2) if small else (24, 5)
    if small:
        TILE = 640
        inpaint.ROOM = 1_100_000
        documents.WORKING = 4032 * 3024        # What phone cameras usually take


def rest():
    """Do one piece of waiting work. False when there is none."""
    if not waiting:
        return False
    work, args = waiting.popitem()[1]
    try:
        work(*args)
    except ValueError:                         # The page changed meanwhile, or can not be measured
        pass
    return True


def provide(name):
    """Take a library into use once it is loaded."""
    if name == "pymupdf" and library.real is None:
        sys.modules.pop("pymupdf")
        library.real = importlib.import_module("pymupdf")
    elif name == "pillow-heif":
        assets.heif()


def missing(method, path, body):
    """The library a request is going to need, so that no change is interrupted half way."""
    if path == "/api/documents":
        wants = method == "POST" and b"%PDF-" in body[:2048]
    else:
        found = re.match(r"/api/documents/([0-9a-f]{12})(/.*)?$", path)
        if not found:
            return None
        if method == "POST" and path.endswith("/assets") and b"ftyp" in body[:2048] and not assets.heif():
            return "pillow-heif"
        try:
            doc = documents.store.get(found[1])
        except (ValueError, OSError):
            return None
        wants = method != "DELETE" or found[2]
        wants = wants and (doc.meta["kind"] == "pdf" or method != "GET" and
                           ("/objects" in path or any(s.get("objects") for s in doc.meta["snapshots"])))
    return "pymupdf" if wants and library.real is None else None


async def handle(method, path, query, headers, body, respond):
    """Answer one request through `respond(status, headers, body)`.

    Otherwise says what has to happen before trying again: "read" the page, or load a package.
    """
    if name := missing(method, path, body):
        return name
    scope = dict(type="http", asgi={"version": "3.0"}, http_version="1.1", method=method,
                 scheme="http", path=path, raw_path=path.encode(), query_string=query.encode(),
                 root_path="", client=("local", 0), server=("local", 80),
                 headers=[(k.lower().encode(), v.encode()) for k, v in headers])
    sent, answer = False, SimpleNamespace(status=500, headers=[], parts=[])

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        if message["type"] == "http.response.start":
            answer.status = message["status"]
            answer.headers = [[k.decode("latin-1"), v.decode("latin-1")]
                              for k, v in message["headers"]]
        elif message["type"] == "http.response.body":
            answer.parts.append(message.get("body", b""))
            if not message.get("more_body"):
                done = respond(answer.status, answer.headers, b"".join(answer.parts))
                if inspect.isawaitable(done):
                    await done
    try:
        await app(scope, receive, send)
    except Unread:
        return "read"
    except Needed as need:
        return str(need)
    except BaseExceptionGroup as group:        # Raised through a task group
        if group.split(Unread)[1] is None:
            return "read"
        needs, others = group.split(Needed)
        if needs and others is None:
            while isinstance(needs, BaseExceptionGroup):
                needs = needs.exceptions[0]
            return str(needs)
        raise
    return None


catalog.ensure()
