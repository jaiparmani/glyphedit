"""Picture editing in PDFs. Results are drawn by MuPDF and, independently, by PDFium."""
import io
import json
import zipfile

import cv2
import numpy as np
import pymupdf as pdf
import pypdfium2 as pdfium
import pytest
from PIL import Image

import pdfs
from objects import assets
from objects.model import fit_crop, placement, tidy
from ocr import registry
from ocr.documents import Blocked, NeedsPassword
from ocr.export import export
from ocr.interfaces import OcrLine

RED = (220, 20, 20)


class Lines:
    """Stands in for OCR on the generated scan."""
    name = "lines"

    def read(self, image):
        h, w = image.shape[:2]
        k = np.array([w / 1240, h / 1754])
        return [OcrLine(t, .97, np.array(q, float) * k) for t, q in pdfs.scan_image()[2]] \
            if w / h < .8 and w > 1000 else []


@pytest.fixture
def make(store):
    registry.override("ocr", Lines())
    yield lambda name, **k: store.create(pdfs.SAMPLES[name](**k), name + ".pdf")
    registry.override("ocr", None)


def put(doc, image, kind="PNG", **options):
    return assets.save(doc.objects.assets, pdfs.data(image, kind, **options), "new." + kind)["id"]


def second(data, n, size):
    """Draw a page with PDFium at a given pixel size."""
    page = pdfium.PdfDocument(data)[n]
    image = page.render(scale=size[0] / page.get_width()).to_numpy()[:, :, ::-1]
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def outside(shape, *quads, pad=6):
    mask = np.ones(shape[:2], np.uint8)
    for q in quads:
        cv2.fillPoly(mask, [np.round(np.asarray(q, float)).astype(np.int32)], 0)
    return cv2.erode(mask, np.ones((2 * pad + 1,) * 2, np.uint8)) > 0


def middle(image, quad, share=.6):
    """Median colour in the centre of a quad."""
    q = np.asarray(quad, float)
    q = q.mean(0) + (q - q.mean(0)) * share
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(q).astype(np.int32)], 1)
    return np.median(image[mask > 0], 0)


def check(doc, n=0, colour=None, at=None, quads=(), label=False):
    """Both renderers must agree with the editor, and nothing else may have changed."""
    info = doc.page(n)
    size = info["width"], info["height"]
    data = export(doc, "pdf", n, 95, label)[0]
    before, shown = doc.original(n), doc.current(n)
    source = second(doc.objects.base(), n, size)
    result = second(data, n, size)
    clean = outside(before.shape, *quads)
    assert (np.abs(before.astype(int) - shown).max(2) > 40)[clean].sum() == 0
    assert (np.abs(source.astype(int) - result).max(2) > 60)[clean].mean() < 1e-5
    again = pdf.open(stream=data, filetype="pdf")[n]
    assert again.rect.width == pytest.approx(info.get("points", [again.rect.width])[0], abs=.01)
    if colour is not None:
        for picture in (shown, result):
            assert np.abs(middle(picture, at) - colour).max() < 14, picture is shown
    return data


def pictures(doc, n=0):
    return [o for o in doc.objects.list(n) if o.type == "image"]


# Finding ----------------------------------------------------------------------------------

@pytest.mark.parametrize("name,count", [("single", 1), ("several", 3), ("repeated", 2),
                                        ("transparent", 1), ("rotated", 1), ("offset", 1), ("clipped", 2),
                                        ("nested", 2), ("inline", 1), ("scanned", 2),
                                        ("hybrid", 4), ("sizes", 1)])
def test_finds_every_picture(make, name, count):
    doc = make(name)
    found = pictures(doc)
    assert len(found) == count
    assert len({o.id for o in found}) == count
    assert all(o.source["width"] > 0 for o in found)


def test_geometry_matches_the_renderer(make):
    """Quads must cover exactly the pixels a picture paints, whatever the page does to it."""
    for name in ("single", "rotated", "offset", "clipped", "nested", "transparent"):
        doc = make(name)
        for o in pictures(doc):
            gone = doc.current(0, without=o.id)
            changed = np.abs(gone.astype(int) - doc.current(0)).max(2) > 24
            ys, xs = np.nonzero(changed)
            q = np.array(o.quad)
            assert np.allclose([xs.min(), ys.min()], q.min(0), atol=24 if name == "transparent" else 4)
            assert np.allclose([xs.max(), ys.max()], q.max(0), atol=24 if name == "transparent" else 4)


def test_scan_regions_are_close(make):
    doc = make("scanned")
    _, boxes, _ = pdfs.scan_image()
    k = doc.page(0)["width"] / 1240
    for box in boxes:
        want = np.array(box) * k
        near = min(np.abs(np.array([*np.min(o.quad, 0), *np.max(o.quad, 0)]) - want).max()
                   for o in pictures(doc))
        assert near < 8
    assert all(o.confidence > .6 for o in pictures(doc))


def test_repeats_are_counted_across_pages(make):
    doc = make("repeated")
    assert [o.repeats for o in doc.objects.everywhere()] == [3, 3, 3]


# Replacing --------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["single", "several", "repeated", "transparent", "rotated",
                                  "offset", "clipped", "nested", "inline", "scanned", "hybrid", "sizes"])
def test_replace_changes_only_the_picture(make, name):
    doc = make(name)
    for o in pictures(doc):
        if name == "hybrid" and o.id == "i0":  # The whole scan
            continue
        doc.objects.edit(0, o.id, dict(asset=put(doc, Image.new("RGB", (400, 300), RED)),
                                       fit="stretch", blend=name not in ("scanned", "hybrid")))
        overlapped = name == "several" and o.id != "i2"
        check(doc, 0, None if overlapped else RED, o.quad, [o.quad, *_covers(doc)])
        doc.move(-1)
        assert np.array_equal(doc.current(0), doc.original(0))


def _covers(doc):
    out = []
    for e in doc.objects.edits(0).values():
        out += doc.objects._extent(e)
    return out


def test_replacement_is_upright(make):
    """Pictures stored bottom-up or on turned pages take an upright replacement."""
    for name in ("clipped", "rotated", "nested", "single"):
        doc = make(name)
        o = pictures(doc)[-1]
        image = Image.new("RGB", (400, 400), RED)
        image.paste((20, 20, 220), (0, 200, 400, 400))
        doc.objects.edit(0, o.id, dict(asset=put(doc, image), fit="stretch", blend=name not in ("scanned", "hybrid")))
        q = np.array(o.quad)
        top = q.mean(0) + (q[:2].mean(0) - q.mean(0)) * .5
        bottom = q.mean(0) + (q[2:].mean(0) - q.mean(0)) * .5
        data = export(doc, "pdf", 0, 95, False)[0]
        for shown in (doc.current(0), second(data, 0, (doc.page(0)["width"], doc.page(0)["height"]))):
            assert shown[int(top[1]), int(top[0])][0] > 180
            assert shown[int(bottom[1]), int(bottom[0])][2] > 180


@pytest.mark.parametrize("fit", ["contain", "cover", "stretch"])
def test_fitting(make, fit):
    doc = make("single")
    o = pictures(doc)[0]                       # 3:2 frame
    tall = Image.new("RGB", (300, 600), RED)
    tall.paste((20, 160, 40), (0, 0, 300, 60))  # A green band along the top tenth
    doc.objects.edit(0, o.id, dict(asset=put(doc, tall), fit=fit))
    shown = doc.current(0)
    x0, y0 = np.min(o.quad, 0).astype(int)
    x1, y1 = np.max(o.quad, 0).astype(int)
    green = shown[y0 + 8, (x0 + x1) // 2]
    side = shown[(y0 + y1) // 2, x0 + 10]
    assert (green[1] > 120) == (fit != "cover")          # Cover trims the top band away
    assert (side.min() > 240) == (fit == "contain")      # Contain leaves paper at the sides
    check(doc, 0, None, None, [o.quad])


def test_transparent_replacement_shows_what_is_behind(make):
    doc = make("transparent")
    o = pictures(doc)[0]
    ghost = Image.new("RGBA", (100, 100), (*RED, 0))
    ghost.paste((*RED, 255), (0, 0, 50, 100))
    doc.objects.edit(0, o.id, dict(asset=put(doc, ghost), fit="stretch", blend=name not in ("scanned", "hybrid")))
    q = np.array(o.quad)
    data = check(doc, 0, None, None, [o.quad])
    for shown in (doc.current(0), second(data, 0, (doc.page(0)["width"], doc.page(0)["height"]))):
        y = int(q.mean(0)[1])
        assert np.abs(shown[y, int(q[0][0] + 60)] - np.array(RED)).max() < 14
        assert np.abs(shown[y, int(q[1][0] - 60)] - np.array([153, 204, 255])).max() < 8


def test_jpeg_goes_in_untouched(make):
    doc = make("single")
    exif = Image.Exif()
    exif[271] = "SecretCamera"
    exif.get_ifd(0x8825)[1] = "N"
    exif.get_ifd(0x8825)[2] = (19.0, 4.0, 33.0)
    raw = pdfs.data(pdfs.photo(800, 600, 9), "JPEG", quality=91, exif=exif.tobytes())
    assert b"SecretCamera" in raw
    key = assets.save(doc.objects.assets, raw, "p.jpg")["id"]
    doc.objects.edit(0, "i0", dict(asset=key))
    out = pdf.open(stream=export(doc, "pdf", 0, 95, True)[0], filetype="pdf")
    streams = [out.xref_stream_raw(i[0]) for i in out[0].get_images()]
    scan = raw[raw.rindex(b"\xff\xda"):]        # The compressed picture data
    embedded = next(s for s in streams if s.endswith(scan))
    # Where and with what a photo was taken stays out of the shared file.
    assert b"SecretCamera" not in embedded and not Image.open(io.BytesIO(embedded)).getexif()


def test_phone_photo_keeps_its_turn(make):
    """A JPEG with a rotation flag is embedded as it is and still appears upright."""
    doc = make("single")
    upright = Image.new("RGB", (300, 400), RED)
    upright.paste((20, 20, 220), (0, 200, 300, 400))
    exif = Image.Exif()
    for flag, stored in ((6, upright.rotate(90, expand=True)), (3, upright.rotate(180)),
                         (8, upright.rotate(-90, expand=True)),
                         (2, upright.transpose(Image.FLIP_LEFT_RIGHT))):
        exif[274] = flag
        key = assets.save(doc.objects.assets, pdfs.data(stored, "JPEG", quality=95,
                                                        exif=exif.tobytes()), "p.jpg")["id"]
        meta = assets.read(doc.objects.assets, key)
        assert (meta["width"], meta["height"]) == (300, 400)
        doc.objects.edit(0, "i0", dict(asset=key, fit="stretch", blend=name not in ("scanned", "hybrid")))
        o = doc.objects.get(0, "i0")
        c, half = np.mean(o.quad, 0), np.ptp(np.array(o.quad), 0) / 4
        shown = doc.current(0)
        assert shown[int(c[1] - half[1]), int(c[0])][0] > 180
        assert shown[int(c[1] + half[1]), int(c[0])][2] > 180
        assert np.asarray(doc.objects.picture(0, "i0"))[20, 150][0] > 180


def test_other_formats(make):
    doc = make("single")
    image = Image.new("RGB", (120, 90), RED)
    for kind in ("WEBP", "HEIF"):
        doc.objects.edit(0, "i0", dict(asset=put(doc, image, kind, quality=95), fit="stretch", blend=name not in ("scanned", "hybrid")))
        assert np.abs(middle(doc.current(0), doc.objects.get(0, "i0").quad) - RED).max() < 14
    cmyk = Image.new("CMYK", (90, 60), (0, 230, 230, 20))
    doc.objects.edit(0, "i0", dict(asset=put(doc, cmyk, "JPEG", quality=95), fit="stretch", blend=name not in ("scanned", "hybrid")))
    assert middle(doc.current(0), doc.objects.get(0, "i0").quad)[0] > 150
    for bad in (b"", b"not a picture", pdfs.data(image)[:200]):
        with pytest.raises(ValueError):
            assets.save(doc.objects.assets, bad)


def test_replace_everywhere_or_once(make):
    doc = make("repeated")
    key = put(doc, Image.new("RGB", (300, 200), RED))
    doc.objects.edit(0, "i0", dict(asset=key))
    assert np.abs(middle(doc.current(1), pictures(doc, 1)[0].quad) - RED).max() > 60
    doc.move(-1)
    doc.objects.edit(0, "i0", dict(asset=key), everywhere=True)
    for n in (0, 1):
        for o in pictures(doc, n):
            assert o.modified
            check(doc, n, RED, o.quad, [p.quad for p in pictures(doc, n)])
    doc.move(-1)                               # One undo takes back every place
    assert not doc.objects.edits()


# Moving, turning, cropping ----------------------------------------------------------------

@pytest.mark.parametrize("name,oid", [("single", "i0"), ("transparent", "i0"), ("rotated", "i0"),
                                      ("clipped", "i0"), ("clipped", "i1"), ("nested", "i0.0.0"),
                                      ("inline", "i0"), ("scanned", "r0"), ("hybrid", "r1"),
                                      ("hybrid", "i1")])
def test_move_and_turn(make, name, oid):
    """The same picture must appear at its new place, turned, in both renderers."""
    doc = make(name)
    o = doc.objects.get(0, oid)
    info = doc.page(0)
    q = np.array(o.quad)
    turn = np.radians(25)
    r = np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    target = np.array([info["width"], info["height"]]) * (.5, .62)
    new = (q - q.mean(0)) @ r * .7 + target
    doc.objects.edit(0, oid, dict(quad=new.tolist()))
    data = check(doc, 0, None, None, [q, new, *_covers(doc)])
    size = 200, 140
    corners = np.float32([[0, 0], [size[0], 0], size, [0, size[1]]])
    flat = lambda image, quad: cv2.warpPerspective(
        cv2.GaussianBlur(image, (0, 0), 2), cv2.getPerspectiveTransform(np.float32(quad), corners), size)
    want = flat(doc.original(0), q).astype(int)
    see_through = (name, oid) in (("transparent", "i0"), ("hybrid", "i1"))
    if see_through:                            # Compare a solid part; what is behind differs
        want = want[60:80, 30:50]
    for shown in (doc.current(0), second(data, 0, (info["width"], info["height"]))):
        got = flat(np.ascontiguousarray(shown), new).astype(int)
        got = got[60:80, 30:50] if see_through else got
        assert np.percentile(np.abs(got - want), 90) < 30


def test_crop_keeps_the_rest_in_place(make):
    doc = make("single")
    o = pictures(doc)[0]
    q = np.array(o.quad)
    half = np.array([q[0], q[:2].mean(0), q[2:].mean(0), q[3]])
    doc.objects.edit(0, "i0", dict(quad=half.tolist(), crop=[0, 0, .5, 1]))
    before, after = doc.original(0).astype(int), doc.current(0).astype(int)
    x0, y0 = (half.min(0) + 4).astype(int)
    x1, y1 = (half.max(0) - 4).astype(int)
    assert np.abs(before[y0:y1, x0:x1] - after[y0:y1, x0:x1]).mean() < 4
    assert after[y0:y1, x1 + 12:x1 + 200].min() > 250
    # The hidden half is still there to bring back.
    doc.objects.edit(0, "i0", dict(quad=q.tolist(), crop=[0, 0, 1, 1]))
    assert np.abs(doc.current(0).astype(int) - before).max() < 40


def test_flip_fade_delete_restore(make):
    doc = make("several")
    o = doc.objects.get(0, "i2")
    q = np.array(o.quad)
    corner = (q[0] + (q[2] - q[0]) * .1).astype(int)
    assert doc.current(0)[corner[1], corner[0]].min() > 140
    doc.objects.edit(0, "i2", dict(flip_h=True))
    assert doc.current(0)[corner[1], corner[0]].min() < 60
    doc.objects.edit(0, "i2", dict(flip_h=False, opacity=.5))
    faded = middle(doc.current(0), [q.mean(0) + v for v in ((-20, 90), (20, 90), (20, 130), (-20, 130))])
    assert np.abs(faded - (255, 210, 127)).max() < 8     # Half orange over white paper
    doc.objects.edit(0, "i2", dict(hidden=True))
    check(doc, 0, None, None, [q])
    # The pictures it covered are whole again.
    assert np.abs(middle(doc.current(0), doc.objects.get(0, "i0").quad) - (0, 0, 128)).max() < 8
    doc.objects.reset(0, "i2")
    assert np.array_equal(doc.current(0), doc.original(0))


def test_nested_edit_leaves_the_other_use_alone(make):
    doc = make("nested")
    a, b = pictures(doc)
    doc.objects.edit(0, a.id, dict(asset=put(doc, Image.new("RGB", (30, 20), RED)), fit="stretch", blend=name not in ("scanned", "hybrid")))
    check(doc, 0, RED, a.quad, [a.quad])
    assert np.abs(middle(doc.current(0), b.quad) - (128, 128, 0)).max() < 8
    text = pdf.open(stream=export(doc, "pdf", 0, 95, False)[0], filetype="pdf")[0].get_text()
    assert text.count("Card") == 2 and "Page text" in text


def test_circle_mask_moves_with_its_picture(make):
    doc = make("clipped")
    o = doc.objects.get(0, "i1")
    q = np.array(o.quad)
    new = q + (300, 1300)
    doc.objects.edit(0, "i1", dict(quad=new.tolist(), asset=put(doc, Image.new("RGB", (50, 50), RED))))
    shown = doc.current(0)
    x0, y0 = (new.min(0) + 12).astype(int)
    assert shown[y0, x0].min() > 240           # Still round: its corner is paper
    assert np.abs(middle(shown, new, .4) - RED).max() < 14


# Adding -----------------------------------------------------------------------------------

def test_add_copy_and_draw(make):
    doc = make("repeated")
    quad = [[200, 900], [600, 900], [600, 1200], [200, 1200]]
    oid = doc.objects.add(0, "image", quad, asset=put(doc, Image.new("RGB", (400, 300), RED)))
    check(doc, 0, RED, quad, [quad])
    copy = doc.objects.add(0, "copy", [[x + 700, y] for x, y in quad], copy=(0, oid))
    assert np.abs(middle(doc.current(0), doc.objects.get(0, copy).quad) - RED).max() < 14
    native_copy = doc.objects.add(1, "copy", quad, copy=(0, "i0"))
    check(doc, 1, (128, 0, 128), quad, [quad])
    doc.objects.edit(1, native_copy, dict(opacity=.9))
    line = doc.objects.add(0, "drawing", points=[[300, 1500], [900, 1500]], color="#00a000", width=20)
    for n in (0, 1):
        assert doc.current(n) is not None
    assert np.abs(doc.current(0)[1500, 600] - np.array([0, 160, 0])).max() < 8
    moved = [[x, y + 200] for x, y in doc.objects.get(0, line).quad]
    doc.objects.edit(0, line, dict(quad=moved))
    assert np.abs(doc.current(0)[1700, 600] - np.array([0, 160, 0])).max() < 8
    doc.objects.reset(0, oid)
    assert oid not in [o.id for o in doc.objects.list(0)]
    # A drawing stays a line in the file.
    out = pdf.open(stream=export(doc, "pdf", 0, 95, False)[0], filetype="pdf")
    assert any(d["type"] == "s" and d["color"] == pytest.approx((0, 160 / 255, 0), abs=.01)
               for d in out[0].get_drawings())


def test_mark_a_missed_region(make):
    doc = make("scanned")
    oid = doc.objects.add(0, "region", [[110, 280], [600, 280], [600, 500], [110, 500]])
    o = doc.objects.get(0, oid)
    doc.objects.edit(0, oid, dict(hidden=True))
    area = doc.current(0)[300:480, 130:580].astype(int)
    assert area.std((0, 1)).max() < 6 and abs(area.mean() - doc.original(0)[560:590, 200:900].mean()) < 5
    check(doc, 0, None, None, [o.quad, *_covers(doc)])
    with pytest.raises(ValueError, match="scanned"):
        make("single").objects.add(0, "region", [[10, 10], [90, 10], [90, 90], [10, 90]])


# Documents --------------------------------------------------------------------------------

def test_scan_text_and_pictures_together(make):
    """The scan stays one untouched picture; edits are placed over it."""
    doc = make("scanned")
    region = next(r for r in doc.regions(0) if r["level"] == "line" and "Coast" in r["text"])
    doc.objects.edit(0, "r1", dict(asset=put(doc, Image.new("RGB", (400, 300), RED)), blend=False))
    doc.edit(0, region["id"], "Walking the New Coast")
    o = doc.objects.get(0, "r1")
    line = np.array(region["quad"]) + [[-9, -9], [60, -9], [60, 9], [-9, 9]]   # It gets longer
    data = check(doc, 0, RED, o.quad, [o.quad, line, *_covers(doc)])
    source = pdf.open(stream=doc.pdf_bytes(), filetype="pdf")
    out = pdf.open(stream=data, filetype="pdf")
    original = source.xref_stream_raw(source[0].get_images()[0][0])
    assert original in [out.xref_stream_raw(i[0]) for i in out[0].get_images()]
    doc.move(-1)
    assert doc.objects.edits() and not doc.edits()


def test_text_edit_and_picture_edit_in_a_pdf(make):
    doc = make("single")
    doc.objects.edit(0, "i0", dict(asset=put(doc, Image.new("RGB", (400, 300), RED))))
    region = next(r for r in doc.regions(0) if r["text"].startswith("A page"))
    doc.edit(0, region["id"], "A page with one image")
    o = doc.objects.get(0, "i0")
    assert o.modified and np.abs(middle(doc.current(0), o.quad) - RED).max() < 14
    data = export(doc, "pdf", 0, 95, True)[0]
    text = pdf.open(stream=data, filetype="pdf")[0].get_text()
    assert "A page with one image" in text and "an image on this page was changed" in text


def test_image_files_take_pictures_too(store):
    registry.override("ocr", Lines())
    image, boxes, _ = pdfs.scan_image()
    raw = pdfs.data(image, "JPEG", quality=92)
    doc = store.create(raw, "scan.jpg")
    o = max(doc.objects.list(0), key=lambda o: np.ptp(np.array(o.quad)[:, 0]))
    doc.objects.edit(0, o.id, dict(asset=put(doc, Image.new("RGB", (400, 300), RED)), blend=False))
    assert np.abs(middle(doc.current(0), o.quad) - RED).max() < 14
    keep = outside(doc.original(0).shape, *_covers(doc))
    assert np.array_equal(doc.current(0)[keep], doc.original(0)[keep])
    out = pdf.open(stream=export(doc, "pdf", 0, 95, True)[0], filetype="pdf")
    assert raw in [out.xref_stream_raw(i[0]) for i in out[0].get_images()]
    png = Image.open(io.BytesIO(export(doc, "png", 0, 95, False)[0]))
    assert png.size == image.size
    registry.override("ocr", None)


def test_undo_redo_and_restart(make, store):
    doc = make("single")
    pages = [doc.current(0).copy()]
    for i in range(12):
        q = np.array(doc.objects.get(0, "i0").quad) + 10
        doc.objects.edit(0, "i0", dict(quad=q.tolist()))
        pages.append(doc.current(0).copy())
    for i in range(11, -1, -1):
        doc.move(-1)
        assert np.array_equal(doc.current(0), pages[i])
    store.open.clear()
    again = store.get(doc.meta["id"])
    for i in range(1, 13):
        again.move(1)
        assert np.array_equal(again.current(0), pages[i])


def test_exported_file_opens_again(make, store):
    doc = make("nested")
    a = pictures(doc)[0]
    doc.objects.edit(0, a.id, dict(asset=put(doc, pdfs.photo(300, 200, 5)), fit="cover"))
    data = export(doc, "pdf", 0, 95, True)[0]
    again = store.create(data, "again.pdf")
    assert len(pictures(again)) == 2
    o = min(pictures(again), key=lambda o: o.quad[0][0])
    again.objects.edit(0, o.id, dict(asset=put(again, Image.new("RGB", (9, 6), RED)), fit="stretch", blend=name not in ("scanned", "hybrid")))
    check(again, 0, RED, o.quad, [o.quad])


def test_exports_say_what_changed(make):
    doc = make("single")
    assert not json.loads(_record(doc))["edited"]
    doc.objects.edit(0, "i0", dict(asset=put(doc, pdfs.photo())))
    data, _, name = export(doc, "pdf", 0, 95, False)
    record = json.loads(pdf.open(stream=data, filetype="pdf").embfile_get("provenance.json"))
    assert name.endswith("-edited.pdf") and record["edited"]
    assert record["changes"][0]["kind"] == "image" and record["changes"][0]["replacement"]["sha256"]
    assert "Images" in record["statement"]


def _record(doc):
    data = export(doc, "pdf", 0, 95, False)[0]
    return pdf.open(stream=data, filetype="pdf").embfile_get("provenance.json")


@pytest.mark.parametrize("name", ["single", "rotated", "offset", "clipped", "scanned"])
def test_label_is_visible_and_can_be_left_out(make, name):
    doc = make(name)
    doc.objects.edit(0, pictures(doc)[-1].id, dict(opacity=.9))
    size = doc.page(0)["width"], doc.page(0)["height"]
    marked, plain = (second(export(doc, "pdf", 0, 95, on)[0], 0, size) for on in (True, False))
    ys, xs = np.nonzero(np.abs(marked.astype(int) - plain).max(2) > 60)
    assert len(ys) > 200 and ys.min() > size[1] * .94 and xs.max() > size[0] * .97
    text = pdf.open(stream=export(doc, "pdf", 0, 95, True)[0], filetype="pdf")[0].get_text()
    assert "an image on this page was changed" in " ".join(text.split())


def test_extract_and_zip(make):
    doc = make("single")
    raw, name = doc.objects.extract(0, "i0")
    assert name.endswith(".jpg") and Image.open(io.BytesIO(raw)).size == (600, 400)
    seen = make("transparent").objects.extract(0, "i0")[0]
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(seen)))[..., 3], np.asarray(pdfs.logo())[..., 3])
    doc = make("repeated")
    with zipfile.ZipFile(io.BytesIO(doc.objects.archive())) as z:
        assert len(z.namelist()) == 1          # Three uses of one picture
    scan = make("scanned")
    scan.objects.list(0)
    with zipfile.ZipFile(io.BytesIO(scan.objects.archive())) as z:
        assert len(z.namelist()) == 2


def test_passwords(store):
    registry.override("ocr", Lines())
    data = pdfs.locked()
    for wrong in (None, "guess"):
        with pytest.raises(NeedsPassword):
            store.create(data, "locked.pdf", wrong)
    doc = store.create(data, "locked.pdf", "open sesame")
    doc.objects.edit(0, "i0", dict(asset=put(doc, Image.new("RGB", (30, 20), RED))))
    check(doc, 0, RED, doc.objects.get(0, "i0").quad, [doc.objects.get(0, "i0").quad])
    with pytest.raises(ValueError, match="owner"):
        store.create(pdfs.locked(allow=False), "locked.pdf", "open sesame")
    registry.override("ocr", None)


def test_identity_documents_stay_protected(make, monkeypatch):
    doc = make("single")
    doc.meta["blocked"] = "This looks like an identity document."
    with pytest.raises(Blocked):
        doc.objects.edit(0, "i0", dict(hidden=True))
    with pytest.raises(Blocked):
        doc.objects.add(0, "drawing", points=[[1, 1], [5, 5]])


def test_bad_requests_change_nothing(make):
    doc = make("single")
    for values in (dict(quad=[[0, 0]] * 4), dict(crop=[.5, 0, .5, 1]), dict(crop=[2, 0, 3, 1]),
                   dict(asset="0" * 16), dict(quad=[[float("nan"), 0]] * 4),
                   dict(quad=[[-900, -900], [-800, -900], [-800, -800], [-900, -800]])):
        with pytest.raises(ValueError):
            doc.objects.edit(0, "i0", values)
    with pytest.raises(ValueError):
        doc.objects.edit(0, "nothing", dict(hidden=True))
    assert len(doc.meta["snapshots"]) == 1


def test_large_document_is_quick(store):
    import time
    registry.override("ocr", Lines())
    start = time.time()
    doc = store.create(pdfs.large(), "large.pdf")
    opened = time.time()
    assert len(doc.objects.everywhere()) == 120
    listed = time.time()
    doc.objects.edit(70, "i0", dict(asset=put(doc, Image.new("RGB", (30, 20), RED))))
    doc.current(70)
    edited = time.time()
    print(f"\n120 pages: open {opened-start:.2f} s, list {listed-opened:.2f} s, edit {edited-listed:.2f} s")
    assert opened - start < 6 and listed - opened < 12 and edited - listed < 5
    registry.override("ocr", None)


def test_fitting_rules():
    wide = [[0, 0], [200, 0], [200, 100], [0, 100]]
    assert fit_crop("contain", 1, wide) == [-.5, 0, 1.5, 1]
    assert fit_crop("cover", 1, wide) == [0, .25, 1, .75]
    m = placement(tidy(wide), [0, 0, .5, 1])
    assert np.allclose(np.array([.5, 1, 1]) @ m, [200, 100, 1])
