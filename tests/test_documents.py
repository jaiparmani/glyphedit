"""Import, history, export and API behaviour."""
import json
from io import BytesIO

import numpy as np
import pymupdf as pdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import service
from app import app
from ocr import documents, samples
from ocr.documents import Conflict, png

from conftest import find

WRITE = {"X-GlyphEdit": "1"}


@pytest.fixture
def client(store, truth_ocr):
    return TestClient(app)


def encoded(kind, **options):
    out = BytesIO()
    Image.fromarray(samples.make("poster").image).save(out, kind, **options)
    return out.getvalue()


def upload(client, data, name):
    return client.post("/api/documents", files={"file": (name, data)}, headers=WRITE)


@pytest.mark.parametrize("kind,options", [
    ("PNG", {}), ("JPEG", {"quality": 90}), ("WEBP", {"lossless": True})])
def test_import_keeps_every_pixel(client, kind, options):
    data = encoded(kind, **options)
    doc = upload(client, data, f"a.{kind.lower()}").json()
    page = doc["pages"][0]
    assert (page["width"], page["height"]) == (1200, 1600)
    shown = client.get(f"/api/documents/{doc['id']}/pages/0/image").content
    assert np.array_equal(np.asarray(Image.open(BytesIO(shown))),
                          np.asarray(Image.open(BytesIO(data)).convert("RGB")))


def test_rejects_bad_files(client):
    for data, reason in [(b"", "empty"), (b"GIF89a....", "Choose a PNG"), (b"%PDF-1.4 x", "PDF"),
                         (encoded("PNG")[:5000], "damaged")]:
        answer = upload(client, data, "x.png")
        assert answer.status_code == 422 and reason in answer.json()["detail"]
    assert client.post("/api/documents", files={"file": b"x"}).status_code == 403
    assert client.get("/api/documents", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/api/documents/../../etc").status_code == 404


def test_edit_undo_redo_and_restore(client):
    doc = client.post("/api/samples/clipping", headers=WRITE).json()
    base = f"/api/documents/{doc['id']}"
    image = lambda: client.get(f"{base}/pages/0/image").content
    first = image()
    regions = client.post(f"{base}/pages/0/detect", headers=WRITE).json()["regions"]
    line = next(r for r in regions if r["text"].startswith("Ferry"))
    word = line["children"][0]
    edit = dict(region_id=line["id"], text="Ferry Times Return")
    patch = client.post(f"{base}/pages/0/preview", headers=WRITE, json=edit)
    assert patch.status_code == 200 and patch.headers["x-overflow"] == "0"
    doc = client.post(f"{base}/pages/0/edits", headers=WRITE, json=edit).json()
    assert doc["history"][-1]["label"] == "“Change” to “Return”"
    second = image()
    assert second != first
    # The committed page is exactly what the preview showed.
    x, y, w, h = map(int, patch.headers["x-patch-box"].split(","))
    page = np.asarray(Image.open(BytesIO(second)))
    assert np.array_equal(page[y:y+h, x:x+w], np.asarray(Image.open(BytesIO(patch.content))))
    clash = client.post(f"{base}/pages/0/edits", headers=WRITE, json=dict(region_id=word, text="X"))
    assert clash.status_code == 409
    doc = client.post(f"{base}/undo", headers=WRITE).json()
    assert not doc["can_undo"] and doc["can_redo"] and image() == first
    client.post(f"{base}/redo", headers=WRITE)
    assert image() == second
    doc = client.delete(f"{base}/pages/0/edits/{line['id']}", headers=WRITE).json()
    assert not doc["edits"] and image() == first
    assert client.post(f"{base}/redo", headers=WRITE).status_code == 422


def test_unchanged_words_keep_their_pixels(open_sample):
    doc = open_sample("clipping")
    region = find(doc, "Old Lighthouse")
    doc.edit(0, region["id"], "Old Lighthouse Closes")
    words = [r for r in doc.regions(0) if r["parent"] == region["id"]]
    limit = int(min(p[0] for p in words[2]["quad"])) - 6
    assert np.array_equal(doc.current(0)[:, :limit], doc.original(0)[:, :limit])


def test_committing_the_same_text_changes_nothing(open_sample):
    for name, start, level in [("clipping", "The lighthouse", "paragraph"), ("notice", "Entry", "line")]:
        doc = open_sample(name)
        region = find(doc, start, level)
        doc.edit(0, region["id"], region["text"])
        assert np.array_equal(doc.current(0), doc.original(0))


def test_box_and_style_changes(open_sample):
    doc = open_sample("clipping")
    region = find(doc, "Local schools", "paragraph")
    style = doc.typography(0, region["id"])["style"]
    flowed = region["text"].replace("\n", " ")
    narrow = [[x if i in (0, 3) else x - 90, y] for i, (x, y) in enumerate(region["quad"])]
    done = doc.preview(0, region["id"], flowed, narrow, {**style, "wrap": True})
    assert done.overflow                       # Taller than the box once narrowed
    fitted = doc.preview(0, region["id"], flowed, narrow, {**style, "wrap": True, "fit": "shrink"})
    assert not fitted.overflow
    moved = [[x + 30, y + 200] for x, y in region["quad"]]
    shifted = doc.preview(0, region["id"], region["text"], moved, style)
    assert shifted.pixels.shape[0] > done.pixels.shape[0]
    red = doc.preview(0, region["id"], region["text"], None, {**style, "color": "#c01010"})
    assert (red.pixels[..., 0].astype(int) - red.pixels[..., 1] > 90).sum() > 500
    with pytest.raises(ValueError, match="has no"):
        doc.preview(0, region["id"], "ह", None, style)


def test_history_survives_restart(open_sample, store):
    doc = open_sample("poster")
    region = find(doc, "Friday")
    doc.edit(0, region["id"], "Friday 19 July")
    page = doc.current(0).copy()
    store.open.clear()
    from ocr import documents
    documents.cache.drop(doc.meta["id"])
    documents.pixel_cache.drop(doc.meta["id"])
    again = store.get(doc.meta["id"])
    assert again is not doc and np.array_equal(again.current(0), page)
    again.move(-1)
    assert np.array_equal(again.current(0), again.original(0))


def test_overlapping_level_conflict(open_sample):
    doc = open_sample("clipping")
    paragraph = find(doc, "The lighthouse", "paragraph")
    doc.edit(0, paragraph["id"], paragraph["text"].replace("Saturday", "Sunday"))
    with pytest.raises(Conflict):
        doc.edit(0, paragraph["children"][0], "x")


def test_exports(client):
    source = BytesIO()
    rgba = Image.fromarray(samples.make("poster").image).convert("RGBA")
    rgba.putpixel((3, 3), (0, 0, 0, 0))
    rgba.save(source, "PNG", dpi=(300, 300))
    doc = upload(client, source.getvalue(), "poster.png").json()
    base = f"/api/documents/{doc['id']}"
    stored = client.get(f"{base}/pages/0/image").content
    # The transparent pixel changes the picture, so use the regions of the known sample.
    from ocr import registry
    engine, page = registry.get("ocr"), samples.make("poster").image
    read = engine.read
    engine.read = lambda _: read(page)
    regions = client.post(f"{base}/pages/0/detect", headers=WRITE).json()["regions"]
    line = next(r for r in regions if r["text"].startswith("Friday"))
    client.post(f"{base}/pages/0/edits", headers=WRITE,
                json=dict(region_id=line["id"], text="Sunday 27 July"))
    current = np.asarray(Image.open(BytesIO(client.get(f"{base}/pages/0/image").content)))
    get = lambda **o: client.post(f"{base}/export", headers=WRITE, json=o)

    answer = get(format="png", label=False)
    assert "poster-edited.png" in answer.headers["content-disposition"]
    out = Image.open(BytesIO(answer.content))
    assert out.size == (1200, 1600) and round(out.info["dpi"][0]) == 300
    assert out.getpixel((3, 3))[3] == 0
    assert np.array_equal(np.asarray(out.convert("RGB")), current)
    record = json.loads(out.info["GlyphEdit provenance"])
    assert record["changes"][0]["before"] == "Friday 18 July"
    assert record["changes"][0]["after"] == "Sunday 27 July"
    assert len(record["source"]["sha256"]) == 64
    assert b"humanEdits" in answer.content

    labelled = np.asarray(Image.open(BytesIO(get(format="png").content)).convert("RGB"))
    rows = np.flatnonzero((labelled != current).any((1, 2)))
    assert len(rows) and rows.min() > 1550     # The label only touches the bottom edge

    jpeg = Image.open(BytesIO(get(format="jpeg", quality=95, label=False).content))
    assert jpeg.size == (1200, 1600) and b"humanEdits" in jpeg.info["xmp"]
    assert np.abs(np.asarray(jpeg.convert("RGB")).astype(int) - current).mean() < 2

    made = pdf.open(stream=get(format="pdf", label=False).content, filetype="pdf")
    assert made[0].rect.width == pytest.approx(1200 * 72 / 300, abs=.1)
    pix = pdf.Pixmap(made, made[0].get_images()[0][0])
    assert (pix.width, pix.height) == (1200, 1600)
    assert json.loads(made.embfile_get("provenance.json"))["edited"]
    assert "humanEdits" in made.get_xml_metadata()
    assert stored


def test_unedited_export_makes_no_claims(client):
    doc = client.post("/api/samples/poster", headers=WRITE).json()
    out = client.post(f"/api/documents/{doc['id']}/export", headers=WRITE, json={"format": "png"})
    image = Image.open(BytesIO(out.content))
    assert np.array_equal(np.asarray(image), samples.make("poster").image)
    assert not json.loads(image.info["GlyphEdit provenance"])["edited"]
    assert "humanEdits" not in image.info["XML:com.adobe.xmp"]


def mixed_pdf():
    """Page 1 has real text, page 2 is a scan."""
    out = pdf.open(stream=service.sample(), filetype="pdf")
    page = out.new_page(width=1200 * .24, height=1600 * .24)
    page.insert_image(page.rect, stream=png(samples.make("poster").image))
    return out.tobytes()


def test_pdf_uses_both_engines_with_one_history(client):
    doc = upload(client, mixed_pdf(), "mixed.pdf").json()
    base = f"/api/documents/{doc['id']}"
    assert [p["mode"] for p in doc["pages"]] == ["exact", "image"]
    assert (doc["pages"][1]["width"], doc["pages"][1]["height"]) == (1200, 1600)
    exact = client.post(f"{base}/pages/0/detect", headers=WRITE).json()["regions"]
    hello = next(r for r in exact if r["text"] == "Hello, Mumbai!")
    assert hello["mode"] == "exact"
    done = client.post(f"{base}/pages/0/edits", headers=WRITE,
                       json=dict(region_id=hello["id"], text="Hello, Pune!"))
    assert done.status_code == 200, done.text
    scan = client.post(f"{base}/pages/1/detect", headers=WRITE).json()["regions"]
    assert scan, "The scan must arrive at its own resolution"
    line = next(r for r in scan if r["text"].startswith("Friday"))
    client.post(f"{base}/pages/1/edits", headers=WRITE, json=dict(region_id=line["id"], text="Friday 19 July"))
    out = client.post(f"{base}/export", headers=WRITE, json={"format": "pdf", "label": False}).content
    made = pdf.open(stream=out, filetype="pdf")
    assert len(made) == 2 and "Hello, Pune!" in made[0].get_text()
    record = client.get(f"{base}/provenance").json()
    assert {c["method"] for c in record["changes"]} == {"image", "original PDF font"}
    for _ in range(2):
        state = client.post(f"{base}/undo", headers=WRITE).json()
    assert state["cursor"] == 0
    made = pdf.open(stream=client.post(f"{base}/export", headers=WRITE, json={"format": "pdf"}).content)
    assert "Hello, Mumbai!" in made[0].get_text()


def test_sensitive_page_is_blocked(client, monkeypatch):
    from ocr import sensitive
    monkeypatch.setattr(sensitive, "check", lambda _: "Not here.")
    doc = client.post("/api/samples/poster", headers=WRITE).json()
    base = f"/api/documents/{doc['id']}"
    found = client.post(f"{base}/pages/0/detect", headers=WRITE).json()
    assert found["doc"]["blocked"] == "Not here."
    edit = dict(region_id=found["regions"][0]["id"], text="x")
    for route in ("edits", "preview"):
        assert client.post(f"{base}/pages/0/{route}", headers=WRITE, json=edit).status_code == 403


def test_fonts_and_classic(client):
    fonts = client.get("/api/fonts").json()
    assert any(f["source"] == "bundled" for f in fonts)
    variable = next(f for f in fonts if f["family"] == "Oswald" and f["weight"] == 700)
    data = client.get(f"/api/fonts/{variable['id']}/file")
    assert data.status_code == 200 and data.content[:4] == b"\0\1\0\0"
    assert client.get("/classic/").status_code == 200
    policy = client.get("/api/health").headers["content-security-policy"]
    assert "jsdelivr" not in policy or not (__import__("app").EDITOR.is_dir())


def test_large_photos_are_made_smaller_where_memory_is_short(tmp_path, monkeypatch):
    """Phones open a photo of 48 megapixels at 12. It stays upright, and says so."""
    monkeypatch.setattr(documents, "WORKING", 400 * 300)
    photo = Image.new("RGB", (800, 600), "white")
    photo.paste((200, 0, 0), (0, 0, 200, 100))
    turned = Image.Exif()
    turned[0x0112] = 6                         # Taken upright: the top left goes to the top right
    data = BytesIO()
    photo.save(data, "JPEG", exif=turned, dpi=(300, 300), quality=95)
    doc = documents.Store(tmp_path).create(data.getvalue(), "photo.jpg")
    page = doc.meta["pages"][0]
    assert (page["width"], page["height"], page["dpi"]) == (300, 400, 150)
    assert doc.public()["reduced"] == [800, 600]
    pixels = doc.original(0)
    assert pixels[20, 280, 1] < 60 and pixels[20, 20, 1] > 230 and pixels[380, 280, 1] > 230
    small = BytesIO()
    photo.resize((400, 300)).save(small, "PNG")
    assert documents.Store(tmp_path).create(small.getvalue(), "small.png").public()["reduced"] is None


def test_wide_areas_are_filled_in_parts_without_seams(monkeypatch):
    from ocr.engines import inpaint
    rng = np.random.default_rng(3)
    paper = np.clip(205 + rng.normal(0, 3, (200, 1200, 1)) + np.linspace(0, 25, 1200)[None, :, None],
                    0, 255).repeat(3, 2).astype(np.uint8)
    page, mask = paper.copy(), np.zeros((200, 1200), np.uint8)
    for x in range(60, 1100, 90):
        mask[80:120, x:x+50] = 255
    page[mask > 0] = 30
    monkeypatch.setattr(inpaint, "ROOM", 100_000)
    parts = inpaint.TextureInpainter._parts(mask > 0)
    assert len(parts) > 2 and all(not mask[:, p[1].start + i.start].any() for p, i in parts)
    filled = inpaint.TextureInpainter().fill(page, mask, np.zeros_like(mask))
    assert (filled[mask == 0] == page[mask == 0]).all()
    assert np.abs(filled.astype(int) - paper).max() < 30
    assert abs(filled[mask > 0].mean() - paper[mask > 0].mean()) < 2
