"""Run by test_pages.py in a process of its own: the browser bridge before any library is loaded."""
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "pages")]

import bridge  # noqa: E402  Comes first, as in the browser
import numpy as np  # noqa: E402
from ocr import samples  # noqa: E402
from ocr.documents import png  # noqa: E402
from ocr.engines.onnx import OnnxEngine  # noqa: E402

engine, needed = OnnxEngine(), []


def call(method, path, body=b"", kind="application/json"):
    answers = []
    for _ in range(5):
        first = asyncio.run(bridge.handle(method, path, "", [["content-type", kind]], body,
                                          lambda *a: answers.append(a)))
        if not first:
            return answers[-1]
        if first != "read":
            needed.append(first)
            bridge.provide(first)
            continue
        step = bridge.reader.advance()
        while step:
            name, shape, value = step
            out = engine.load()[name].run(None, {"x": np.asarray(value).reshape(shape)})[0]
            step = bridge.reader.advance(out.ravel(), out.shape)
    raise AssertionError("never answered")


def upload(data):
    body = b'--cut\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n\r\n' + data + b"\r\n--cut--\r\n"
    status, _, answer = call("POST", "/api/documents", body, "multipart/form-data; boundary=cut")
    assert status == 200, answer
    return json.loads(answer)


bridge.configure(True)
doc = upload(png(samples.make("poster").image))
base = f"/api/documents/{doc['id']}"
page = base + "/pages/0"
lines = [r for r in json.loads(call("POST", page + "/detect")[2])["regions"] if r["level"] == "line"]
line = next(r for r in lines if r["text"].startswith("Friday"))
quick = json.loads(call("GET", page + "/objects")[2])
assert call("GET", page + "/image")[2][:4] == b"\x89PNG"
assert json.loads(call("GET", f"{page}/regions/{line['id']}/typography")[2])["matches"]
assert "warm" in bridge.waiting
while bridge.rest():
    pass
edit = json.dumps(dict(region_id=line["id"], text="Sunday 27 July")).encode()
assert call("POST", page + "/preview", edit)[0] == 200
assert call("POST", page + "/edits", edit)[0] == 200
assert call("POST", base + "/export", b'{"format": "png"}')[0] == 200
assert needed == [], needed                    # A photo can be edited without the PDF library
assert call("POST", base + "/export", b'{"format": "pdf"}')[2][:5] == b"%PDF-"
assert needed == ["pymupdf"], needed

# The quick list of pictures is the one the PDF library would give.
objects = bridge.documents.store.get(doc["id"]).objects
objects._rows = objects._native
objects._file(0).unlink()
assert [o.public() for o in objects.count(objects.list(0))] == quick

import pdfs  # noqa: E402
assert upload(pdfs.SAMPLES["single"]())["kind"] == "pdf"
print("fine")
