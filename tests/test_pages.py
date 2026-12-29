"""The static site: recognition without PaddlePaddle, and the API without a server.

Needs onnxruntime and models/ (see tools/convert_models.py or build_site.sh).
"""
import asyncio
import difflib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pages"))
pytest.importorskip("onnxruntime")
if not (ROOT / "models" / "rec.onnx").exists():
    pytest.skip("The converted models are missing.", allow_module_level=True)

import pdfs
import photos
from ocr import documents, registry, samples
from ocr.catalog import DATA, catalog
from ocr.engines import onnx
from ocr.engines.onnx import OnnxEngine


@pytest.fixture(scope="module")
def engine():
    return OnnxEngine()


@pytest.mark.parametrize("name", ["clipping", "poster", "magazine", "notice", "sideways"])
def test_reads_samples(engine, name):
    sample = samples.make(name)
    lines = [line.text for line in engine.read(sample.image)]
    for item in sample.truth:
        assert max(difflib.SequenceMatcher(None, item.text, t).ratio() for t in lines) > .97, item.text
    assert len(lines) == len(sample.truth)


@pytest.mark.parametrize("name", photos.SCENES)
def test_reads_photos(engine, name):
    # Small capitals are read as capitals; the layout step turns them back.
    lines = [line.text.lower() for line in engine.read(photos.make(name).image)]
    assert photos.SCENES[name][1].lower() in lines


@pytest.fixture
def call(engine, store):
    """Send a request the way the worker does."""
    import bridge
    registry.override("ocr", bridge.reader)
    answers = []

    def send(method, path, body=None, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode() if body is not None else b""
        args = (method, path, "", [["content-type", kind]], data,
                lambda *answer: answers.append(answer))
        first = asyncio.run(bridge.handle(*args))
        assert first in (None, "read")         # Every library is there already
        if first:                              # What the worker does with onnxruntime-web
            step = bridge.reader.advance()
            while step:
                name, shape, value = step
                out = engine.load()[name].run(None, {"x": np.asarray(value).reshape(shape)})[0]
                step = bridge.reader.advance(out.ravel(), out.shape)
            assert not asyncio.run(bridge.handle(*args))
        return answers[-1]
    yield send
    registry.override("ocr", None)


def test_api_without_a_server(call):
    status, _, body = call("POST", "/api/samples/poster")
    assert status == 200
    doc = json.loads(body)
    page = f"/api/documents/{doc['id']}/pages/0"
    found = json.loads(call("POST", page + "/detect")[2])["regions"]
    line = next(r for r in found if r["level"] == "line" and r["text"].startswith("Friday"))
    edit = dict(region_id=line["id"], text="Sunday 27 July")
    status, headers, body = call("POST", page + "/preview", edit)
    assert status == 200 and body[:4] == b"\x89PNG" and "x-patch-box" in dict(headers)
    assert json.loads(call("POST", page + "/edits", edit)[2])["can_undo"]
    status, headers, body = call("POST", f"/api/documents/{doc['id']}/export",
                                 dict(format="pdf", page=0))
    assert status == 200 and body[:5] == b"%PDF-"
    assert call("POST", page + "/preview", dict(region_id="nope", text="x"))[0] == 404
    assert call("POST", page + "/edits", {})[0] == 422


def upload(call, path, name, data):
    body = (f'--cut\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n").encode() + data + b"\r\n--cut--\r\n"
    status, _, answer = call("POST", path, body, "multipart/form-data; boundary=cut")
    assert status == 200, answer
    return json.loads(answer)


@pytest.mark.parametrize("name", ["single", "scanned", "hybrid"])
def test_pictures_without_a_server(call, name):
    doc = upload(call, "/api/documents", name + ".pdf", pdfs.SAMPLES[name]())
    base = f"/api/documents/{doc['id']}"
    found = json.loads(call("GET", base + "/pages/0/objects")[2])
    pictures = [o for o in found if o["type"] == "image" and not o["locked"]]
    assert pictures
    if name != "single":                       # Found on the scan, after its text was read
        assert any(o["origin"] == "vision" for o in pictures)
    asset = upload(call, base + "/assets", "new.png", pdfs.data(pdfs.flat((200, 30, 60))))
    target = base + "/pages/0/objects/" + pictures[-1]["id"]
    status, _, body = call("PUT", target, dict(asset=asset["id"]))
    assert status == 200 and json.loads(body)["doc"]["can_undo"]
    assert call("GET", target + "/source")[2][:4] == b"\x89PNG"
    assert call("GET", base + "/images.zip")[2][:2] == b"PK"
    assert call("POST", base + "/export", dict(format="pdf", page=0))[2][:5] == b"%PDF-"


def test_pdf_library_waits_until_it_is_needed(tmp_path):
    """In the browser it takes 400 MB, more than a phone can spare for a photo."""
    catalog.ensure()                           # Measuring the fonts takes minutes, so share that
    (tmp_path / "cache").symlink_to(DATA / "cache")
    done = subprocess.run([sys.executable, "-c", "import late_library"], cwd=ROOT / "tests",
                          capture_output=True, text=True, timeout=600,
                          env=os.environ | {"GLYPHEDIT_DATA": str(tmp_path)})
    assert done.stdout.strip().endswith("fine"), done.stderr[-2000:]


@pytest.mark.parametrize("side", [600, 700, 1184, 1216, 1600, 4000])
@pytest.mark.parametrize("most", [640, 704])
def test_tiles_cover_a_page_and_overlap(side, most):
    size, starts = onnx.spread(side, most)
    assert size <= most and starts[0] == 0 and starts[-1] + size == side
    assert all(a + size - b >= 2 * onnx.EDGE for a, b in zip(starts, starts[1:]))


def test_site_contains_every_module(tmp_path):
    import zipfile
    sys.path.insert(0, str(ROOT / "tools"))
    import build_pages
    build_pages.pack_code(tmp_path / "app.zip")
    names = zipfile.ZipFile(tmp_path / "app.zip").namelist()
    assert {"objects/pages.py", "objects/native.py", "ocr/export.py", "bridge.py"} <= set(names)
