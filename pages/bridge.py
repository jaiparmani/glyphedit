"""Runs the GlyphEdit API inside the browser, for the static site.

The page's worker calls `handle` instead of a server. It drives the same FastAPI routes, so
both versions of the app behave alike.
"""
import inspect
from types import SimpleNamespace

import anyio.to_thread
import numpy as np


async def _inline(work, *args, **_):
    """Browsers give Python one thread, so blocking work simply runs in place."""
    return work(*args)

anyio.to_thread.run_sync = _inline

from fastapi import FastAPI  # noqa: E402

from ocr import registry  # noqa: E402
from ocr.api import install  # noqa: E402
from ocr.catalog import catalog  # noqa: E402
from ocr.engines import onnx  # noqa: E402

DETECT = 1600                                  # Longest side in pixels when looking for text
TILE = 640                                     # Seen at once, so that phones do not run out of memory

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


async def handle(method, path, query, headers, body, respond):
    """Answer one request through `respond(status, headers, body)`. True if a page needs reading."""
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
        return True
    except BaseExceptionGroup as group:        # Raised through a task group
        if group.split(Unread)[1] is None:
            return True
        raise
    return False


catalog.ensure()
