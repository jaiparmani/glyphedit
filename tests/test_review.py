"""Corrections, many edits at once, notes, reset, searchable export and failure answers."""
import json
import logging

import cv2
import numpy as np
import pymupdf as pdf
import pytest
from fastapi.testclient import TestClient
from io import BytesIO
from PIL import Image

import pdfs
from ocr import journal, registry
from test_documents import WRITE


@pytest.fixture
def client(store, truth_ocr):
    from app import app
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def poster(client):
    doc = client.post("/api/samples/clipping", headers=WRITE).json()
    base = f"/api/documents/{doc['id']}"
    regions = client.post(f"{base}/pages/0/detect", headers=WRITE).json()["regions"]
    return base, regions


def line(regions, start):
    return next(r for r in regions if r["level"] == "line" and r["text"].startswith(start))


def pixels(client, base, original=False):
    data = client.get(f"{base}/pages/0/image" + ("?original=1" if original else "")).content
    return np.asarray(Image.open(BytesIO(data)).convert("RGB"))


def test_correcting_what_was_read_leaves_the_page_alone(client, poster):
    base, regions = poster
    before, target = pixels(client, base), line(regions, "Ferry")
    word = next(r for r in regions if r["parent"] == target["id"])
    fixed = "Fairy" + target["text"][5:]
    answer = client.put(f"{base}/pages/0/regions/{word['id']}/text", headers=WRITE,
                        json=dict(text="Fairy"))
    assert answer.status_code == 200
    now = {r["id"]: r for r in answer.json()["regions"]}
    assert now[target["id"]]["text"] == fixed and now[target["id"]]["recognised"] == target["text"]
    assert now[target["id"]]["corrected"] and [now[c]["text"] for c in now[target["id"]]["children"]] \
        == fixed.split()
    assert fixed in now[target["parent"]]["text"]
    assert (pixels(client, base) == before).all()
    record = client.get(f"{base}/provenance").json()
    assert record["transcription"] == [dict(page=1, recognised=target["text"], corrected=fixed)]
    assert not record["edited"]
    # It survives reopening and later edits start from it.
    again = client.post(f"{base}/pages/0/detect", headers=WRITE).json()["regions"]
    assert line(again, "Fairy")["text"] == fixed


def test_edited_text_can_not_be_corrected_underneath(client, poster):
    base, regions = poster
    target = line(regions, "Ferry")
    client.post(f"{base}/pages/0/edits", headers=WRITE, json=dict(region_id=target["id"], text="Boats"))
    answer = client.put(f"{base}/pages/0/regions/{target['id']}/text", headers=WRITE, json=dict(text="x"))
    assert answer.status_code == 409


def test_many_edits_are_one_step_and_all_or_nothing(client, poster):
    base, regions = poster
    a, b = line(regions, "Ferry"), line(regions, "Old")
    edits = [dict(page=0, region_id=r["id"], text=r["text"] + " again") for r in (a, b)]
    before = pixels(client, base)
    bad = client.post(f"{base}/batch", headers=WRITE,
                      json=dict(edits=[*edits, dict(page=0, region_id="l999", text="x")]))
    assert bad.status_code == 404
    assert client.get(base).json()["cursor"] == 0 and (pixels(client, base) == before).all()
    done = client.post(f"{base}/batch", headers=WRITE, json=dict(edits=edits, label="Replaced")).json()
    assert done["cursor"] == 1 and len(done["edits"]) == 2 and done["history"][1]["label"] == "Replaced"
    undone = client.post(f"{base}/undo", headers=WRITE).json()
    assert not undone["edits"] and (pixels(client, base) == before).all()


def test_reset_takes_everything_back_and_can_be_undone(client, poster):
    base, regions = poster
    before = pixels(client, base)
    client.post(f"{base}/pages/0/edits", headers=WRITE,
                json=dict(region_id=line(regions, "Ferry")["id"], text="Boats"))
    changed = pixels(client, base)
    doc = client.post(f"{base}/reset", headers=WRITE).json()
    assert not doc["edits"] and (pixels(client, base) == before).all()
    assert not client.get(f"{base}/provenance").json()["edited"]
    client.post(f"{base}/undo", headers=WRITE)
    assert (pixels(client, base) == changed).all()
    client.post(f"{base}/redo", headers=WRITE)
    assert client.post(f"{base}/reset", headers=WRITE).status_code == 422


def test_reset_and_batch_with_pdf_text(client):
    data = pdfs.simple() if hasattr(pdfs, "simple") else client.get("/sample").content
    doc = client.post("/api/documents", headers=WRITE, files=dict(file=("a.pdf", data))).json()
    base = f"/api/documents/{doc['id']}"
    regions = client.post(f"{base}/pages/0/detect", headers=WRITE).json()["regions"]
    target = next(r for r in regions if len(r["text"]) > 4)
    text = target["text"][:-1]
    done = client.post(f"{base}/batch", headers=WRITE,
                       json=dict(edits=[dict(page=0, region_id=target["id"], text=text)]))
    assert done.status_code == 200, done.text
    changes = client.get(f"{base}/provenance").json()["changes"]
    assert [(c["before"], c["after"]) for c in changes] == [(target["text"], text)]
    client.post(f"{base}/reset", headers=WRITE)
    assert not client.get(f"{base}/provenance").json()["changes"]
    out = client.post(f"{base}/export", headers=WRITE, json={"format": "pdf"}).content
    assert target["text"] in pdf.open(stream=out)[0].get_text()


def test_official_records_get_notes_and_keep_their_content(client, poster, monkeypatch):
    from ocr import sensitive
    monkeypatch.setattr(sensitive, "check", lambda _: "Not here.")
    base, regions = poster
    client.post(f"{base}/pages/0/detect?force=true", headers=WRITE)
    target = line(regions, "Ferry")
    assert client.post(f"{base}/pages/0/edits", headers=WRITE,
                       json=dict(region_id=target["id"], text="x")).status_code == 403
    before = client.get(base).json()
    doc = client.put(f"{base}/pages/0/regions/{target['id']}/note", headers=WRITE,
                     json=dict(text="Winter boats")).json()
    assert doc["notes"][0]["original"] == target["text"]
    assert (pixels(client, base) == pixels(client, base, True)).all()
    # The export preview shows the note, under a new address so that no old picture is reused.
    assert doc["pages"][0]["version"] != before["pages"][0]["version"]
    shown = client.get(f"{base}/pages/0/image?label=1").content
    assert shown != client.get(f"{base}/pages/0/image").content
    out = client.post(f"{base}/export", headers=WRITE, json={"format": "pdf"}).content
    page = pdf.open(stream=out)[0]
    notes = [a for a in page.annots() if "Winter boats" in a.info["content"]]
    assert {a.type[1] for a in notes} == {"Square", "FreeText"}
    # The note hides nothing: the paper beneath it is blank.
    spot = next(a.rect for a in notes if a.type[1] == "FreeText") + (2, 2, -2, -2)
    k = pixels(client, base).shape[1] / page.rect.width
    x0, y0, x1, y1 = (int(v * k) for v in spot)
    assert np.ptp(cv2.GaussianBlur(pixels(client, base)[y0:y1, x0:x1], (0, 0), 3).mean(2)) < 25
    # Without its annotations the page is the original, pixel for pixel.
    image = pdf.Pixmap(page.parent, page.get_images()[0][0])
    kept = np.frombuffer(image.samples, np.uint8).reshape(image.height, image.width, image.n)[..., :3]
    assert (kept == pixels(client, base, True)).all()
    shown = Image.open(BytesIO(client.post(f"{base}/export", headers=WRITE, json={"format": "png"}).content))
    assert shown.size == kept.shape[1::-1]
    difference = np.abs(np.asarray(shown.convert("RGB")).astype(int) - kept).max(2)
    assert (difference > 40).any()             # The note is visible in pictures too
    assert client.put(f"{base}/pages/0/regions/{target['id']}/note", headers=WRITE,
                      json=dict(text="")).json()["notes"] == []


def test_exported_scan_can_be_searched(client, poster):
    base, regions = poster
    target, other = line(regions, "Ferry"), line(regions, "Old")
    client.post(f"{base}/pages/0/edits", headers=WRITE, json=dict(region_id=target["id"], text="Winter Boats"))
    out = client.post(f"{base}/export", headers=WRITE, json={"format": "pdf"}).content
    page = pdf.open(stream=out)[0]
    assert page.search_for("Winter Boats") and not page.search_for(target["text"])
    found = pdf.Rect()
    for part in page.search_for(other["text"]):
        found |= part
    k = page.rect.width / max(1, pixels(client, base).shape[1])
    box = np.array(other["quad"]) * k
    assert abs(found.x0 - box[:, 0].min()) < 6 and abs(found.x1 - box[:, 0].max()) < 6
    assert abs((found.y0 + found.y1) / 2 - box[:, 1].mean()) < np.ptp(box[:, 1]) * .3
    plain = client.post(f"{base}/export", headers=WRITE,
                        json={"format": "pdf", "searchable": False}).content
    a, b = (cv2.cvtColor(np.frombuffer(p.samples, np.uint8).reshape(p.height, p.width, 3), cv2.COLOR_RGB2GRAY)
            for p in (pdf.open(stream=x)[0].get_pixmap(dpi=100) for x in (out, plain)))
    assert (a == b).all()                      # The text layer can not be seen


def test_crashes_are_answered_and_logged_without_contents(client, poster, monkeypatch, caplog):
    base, regions = poster
    secret = "Mrs Example, 12 Private Road"

    def broken(*_):
        raise RuntimeError(secret)
    monkeypatch.setattr("ocr.documents.Document.edit", broken)
    journal.log.propagate = True
    with caplog.at_level(logging.INFO, "glyphedit"):
        answer = client.post(f"{base}/pages/0/edits", headers=WRITE,
                             json=dict(region_id=regions[0]["id"], text=secret))
    body = answer.json()
    assert answer.status_code == 500 and body["request_id"] == answer.headers["x-request-id"]
    assert "saved edits are safe" in body["detail"] and secret not in answer.text
    entry = next(json.loads(r.message) for r in caplog.records if body["request_id"] in r.message)
    assert entry["error"] == "RuntimeError" and entry["route"].endswith("/edits") and entry["at"]
    assert secret not in caplog.text and base.rsplit("/", 1)[1] not in caplog.text


def test_failing_recognition_says_so_and_recovers(client, monkeypatch):
    doc = client.post("/api/samples/poster", headers=WRITE).json()
    url = f"/api/documents/{doc['id']}/pages/0/detect"

    class Broken:
        name = "broken"

        def read(self, image):
            raise RuntimeError("predictor")
    good = registry.get("ocr")
    registry.override("ocr", Broken())
    answer = client.post(url, headers=WRITE)
    assert answer.status_code == 503 and "edits are safe" in answer.json()["detail"]
    registry.override("ocr", good)
    assert client.post(url, headers=WRITE).json()["regions"]


def test_readiness_names_what_is_missing(client, monkeypatch):
    import app
    monkeypatch.setitem(app.STATE, "fonts", "ready")
    monkeypatch.setitem(app.STATE, "recognition", "failed")
    answer = client.get("/api/ready")
    assert answer.status_code == 503 and answer.json()["checks"]["recognition"] == "failed"
    monkeypatch.setitem(app.STATE, "recognition", "ready")
    assert client.get("/api/ready").json()["ready"]
    assert client.get("/api/health").json()["ok"]


def test_tidy_removes_leftovers_but_no_documents(tmp_path):
    import os
    from ocr.documents import Store, png
    here = Store(tmp_path)
    doc = here.create(png(np.full((40, 60, 3), 255, np.uint8)), "a.png")
    dead, fresh = tmp_path / "0123456789ab", tmp_path / "ba9876543210"
    other = tmp_path / "my files"
    for folder in (dead, fresh, other):
        folder.mkdir()
    part = doc.folder / "p0.png.part"
    part.write_bytes(b"x")
    for path in (dead, part, other):
        os.utime(path, (0, 0))
    assert here.tidy() == 2
    assert not dead.exists() and not part.exists() and fresh.exists() and other.exists()
    assert here.get(doc.meta["id"]).meta["id"] == doc.meta["id"]
