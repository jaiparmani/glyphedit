"""Picture editing over HTTP, the way the editor uses it."""
import io
import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import pdfs
from ocr import registry
from test_objects import RED, Lines


@pytest.fixture
def client(store):
    from app import app
    registry.override("ocr", Lines())
    yield TestClient(app, headers={"X-GlyphEdit": "1"})
    registry.override("ocr", None)


def upload(client, data, name="file.pdf", **form):
    return client.post("/api/documents", files=dict(file=(name, data)), data=form)


def test_whole_workflow(client):
    doc = upload(client, pdfs.repeated()).json()
    base = f"/api/documents/{doc['id']}"
    assert doc["pages"][0]["scale"] == pytest.approx(72 / 200, abs=.001)
    found = client.get(f"{base}/pages/0/objects").json()
    assert [o["repeats"] for o in found] == [3, 3]
    everything = client.get(f"{base}/pages/0/objects?every=true").json()
    assert {"page", "text", "image"} <= {o["type"] for o in everything}
    asset = client.post(f"{base}/assets", files=dict(
        file=("red.png", pdfs.data(Image.new("RGB", (90, 60), RED))))).json()
    assert client.get(f"{base}/assets/{asset['id']}?size=32").headers["content-type"] == "image/png"
    one = client.put(f"{base}/pages/0/objects/i0", json=dict(asset=asset["id"])).json()
    assert [o["modified"] for o in one["objects"]] == [True, False]
    assert one["doc"]["pages"][0]["version"] != doc["pages"][0]["version"]
    assert one["doc"]["pages"][1]["version"] == doc["pages"][1]["version"]
    every = client.put(f"{base}/pages/0/objects/i0", json=dict(asset=asset["id"], scope="all")).json()
    assert len(every["doc"]["objects"]) == 3
    copy = client.post(f"{base}/pages/1/objects", json=dict(kind="copy", copy_of=[0, "i1"])).json()
    assert copy["id"] in [o["id"] for o in copy["objects"]]
    line = client.post(f"{base}/pages/1/objects", json=dict(
        kind="drawing", points=[[10, 10], [200, 300]], color="#ff0000")).json()
    assert line["objects"][-1]["type"] == "drawing"
    gone = client.delete(f"{base}/pages/1/objects/{line['id']}").json()
    assert line["id"] not in [o["id"] for o in gone["objects"]]
    for path in ("source?size=64", "extract"):
        assert client.get(f"{base}/pages/0/objects/i0/{path}").status_code == 200
    images = client.get(f"{base}/images").json()
    assert len(images["images"]) == 4 and images["pending"] == []
    names = zipfile.ZipFile(io.BytesIO(client.get(f"{base}/images.zip").content)).namelist()
    assert len(names) == 1
    without = client.get(f"{base}/pages/0/image?without=i0")
    assert without.content != client.get(f"{base}/pages/0/image").content
    done = client.post(f"{base}/export", json=dict(format="pdf"))
    assert done.status_code == 200 and "edited" in done.headers["content-disposition"]


def test_original_size(client):
    doc = upload(client, pdfs.single()).json()
    base = f"/api/documents/{doc['id']}"
    asset = client.post(f"{base}/assets", files=dict(
        file=("a.png", pdfs.data(Image.new("RGB", (300, 150), RED), dpi=(150, 150))))).json()
    o = client.put(f"{base}/pages/0/objects/i0",
                   json=dict(asset=asset["id"], fit="original")).json()["objects"][0]
    (x0, y0), _, (x1, y1), _ = o["quad"]
    assert (x1 - x0, y1 - y0) == pytest.approx((400, 200), abs=1)    # 2 by 1 inches at 200 dpi


def test_scanned_pages_are_searched_on_request(client):
    doc = upload(client, pdfs.scanned()).json()
    base = f"/api/documents/{doc['id']}"
    assert client.get(f"{base}/images").json()["pending"] == [0]
    assert len(client.get(f"{base}/pages/0/objects").json()) == 2
    listed = client.get(f"{base}/images").json()
    assert listed["pending"] == [] and len(listed["images"]) == 2


def test_errors(client):
    locked = upload(client, pdfs.locked())
    assert locked.status_code == 401 and "password" in locked.json()["detail"]
    assert upload(client, pdfs.locked(), password="open sesame").status_code == 200
    base = f"/api/documents/{upload(client, pdfs.single()).json()['id']}"
    assert client.put(f"{base}/pages/0/objects/nope", json=dict(hidden=True)).status_code == 422
    assert client.put(f"{base}/pages/9/objects/i0", json=dict(hidden=True)).status_code in (404, 422)
    assert client.get(f"{base}/assets/..%2f..%2fdoc").status_code in (404, 422)
    assert client.put(f"{base}/pages/0/objects/i0", json=dict(asset="../../../etc/pass")).status_code == 422
    bad = client.post(f"{base}/assets", files=dict(file=("a.png", b"<svg/>")))
    assert bad.status_code == 422
    del client.headers["X-GlyphEdit"]
    assert client.put(f"{base}/pages/0/objects/i0", json=dict(hidden=True)).status_code == 403


def test_preview_shows_what_an_export_shows(client):
    doc = upload(client, pdfs.data(pdfs.photo(900, 700)), "photo.png").json()
    page = f"/api/documents/{doc['id']}/pages/0"
    image = lambda query="": Image.open(io.BytesIO(client.get(f"{page}/image{query}").content)).convert("RGB")
    assert image("?label=1").tobytes() == image().tobytes()          # Nothing changed, no label
    asset = client.post(f"/api/documents/{doc['id']}/assets", files=dict(
        file=("red.png", pdfs.data(Image.new("RGB", (90, 60), RED))))).json()
    added = client.post(f"{page}/objects", json=dict(
        kind="image", asset=asset["id"], quad=[[50, 50], [350, 50], [350, 250], [50, 250]]))
    assert added.status_code == 200
    for label, query in ((True, "?label=1"), (False, "")):
        done = client.post(f"/api/documents/{doc['id']}/export", json=dict(format="png", label=label))
        assert Image.open(io.BytesIO(done.content)).convert("RGB").tobytes() == image(query).tobytes()
    assert image("?label=1").tobytes() != image().tobytes()
    assert image("?original=1&label=1").tobytes() == image("?original=1").tobytes()
