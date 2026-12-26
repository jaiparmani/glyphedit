"""The static site: recognition without PaddlePaddle, and the API without a server.

Needs onnxruntime and models/ (see tools/convert_models.py or build_site.sh).
"""
import asyncio
import difflib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pages"))
pytest.importorskip("onnxruntime")
if not (ROOT / "models" / "rec.onnx").exists():
    pytest.skip("The converted models are missing.", allow_module_level=True)

import photos
from ocr import documents, registry, samples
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


def test_api_without_a_server(engine, store):
    import bridge
    registry.override("ocr", bridge.reader)
    answers = []

    def call(method, path, body=None):
        data = json.dumps(body).encode() if body is not None else b""
        args = (method, path, "", [["content-type", "application/json"]], data,
                lambda *answer: answers.append(answer))
        unread = asyncio.run(bridge.handle(*args))
        if unread:                             # What the worker does with onnxruntime-web
            step = bridge.reader.advance()
            while step:
                name, shape, value = step
                out = engine.load()[name].run(None, {"x": np.asarray(value).reshape(shape)})[0]
                step = bridge.reader.advance(out.ravel(), out.shape)
            assert not asyncio.run(bridge.handle(*args))
        return answers[-1]
    try:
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
    finally:
        registry.override("ocr", None)
