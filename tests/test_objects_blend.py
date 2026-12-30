"""New pictures on scans and photos must look as if the page had been printed with them."""
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf as pdf
import pytest
from PIL import Image

import pdfs
import printed
from objects import assets, blend, place
from objects.regions import ContrastRegions, overlap
from ocr import documents, registry
from ocr.export import export
from test_objects import middle, put, second

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
from pictures import find, inside, measure, open_page, swap  # noqa: E402


@pytest.fixture
def pages(store, monkeypatch):
    monkeypatch.setattr(documents, "store", store)
    yield store
    registry.override("ocr", None)


# Most colour distance inside, at the edge, and least and most grain compared with the ideal.
LIMITS = dict(newspaper=(5.5, 3.5, .8, 1.3), magazine=(2, 1.5, .8, 1.3), matte=(4.5, 1.7, .8, 1.3),
              poster=(2.8, 2.2, .7, 1.3), blocky=(4.5, 3.8, .6, 1.4), dark=(2.8, 2, .8, 1.3),
              card=(5.5, 1.2, .8, 1.3), tiny=(7.5, 3.6, .7, 1.4), screenshot=(.1, .1, .99, 1.01), report=(.1, .1, .99, 1.01),
              copied=(5.5, 3.2, .7, 1.7), coarse=(5.5, 3.3, .7, 2), fine=(6.5, 2.6, .6, 1.3), moon=(5, 3.8, .7, 1.4),
              night=(2, 1.5, .4, 1.3), nightnews=(4.2, 2, .4, 1.3),
              veryfine=(4.5, 2, .6, 1.7), neutral=(4.2, 1.8, .7, 1.3),
              leaflet=(1.5, 2, .7, 1.4), dimphone=(4.2, 3, .8, 1.3), slanted=(5.5, 3.3, .8, 1.3), paleold=(2.5, 2.5, .8, 1.3),
              gazette=(4, 2.5, .7, 1.3), laid=(2.5, 1.6, .8, 1.3))


@pytest.mark.parametrize("name", LIMITS)
def test_looks_like_the_page_printed_again(pages, name):
    shot, ideal, new = printed.pair(name)
    doc, o, (plain, shown), _ = swap(shot, new)
    got, old = (measure(i, ideal.image, shot.where) for i in (shown, plain))
    colour, edge, least, most = LIMITS[name]
    assert got["inside"] <= colour and got["edge"] <= edge and least <= got["grain"] <= most, got
    assert name in ("screenshot", "report", "magazine", "night", "nightnews") or got["edge"] < .6 * old["edge"]
    far = ~inside(shown.shape, shot.where, 14)
    assert np.array_equal(shown[far], shot.image[far])


def test_files_show_the_same_as_the_screen(pages):
    shot, _, new = printed.pair("matte")
    doc, o, (_, shown), _ = swap(shot, new)
    assert np.array_equal(np.array(Image.open(io.BytesIO(export(doc, "png", 0, 95, False)[0])).convert("RGB")), shown)
    size = shown.shape[1::-1]                  # PDFium's own scaling differs a little everywhere
    usual = np.abs(second(doc.objects.base(), 0, size).astype(int) - shot.image)
    result = np.abs(second(export(doc, "pdf", 0, 95, False)[0], 0, size).astype(int) - shown)
    assert result.max() <= usual.max() + 4 and result.mean() < usual.mean() + .2
    data, name = doc.objects.extract(0, o.id)  # The picture itself is never touched
    assert data == documents.png(new) and name.endswith(".png")


def test_same_pixels_every_time(pages):
    shot, _, new = printed.pair("card")
    doc, o, (plain, shown), _ = swap(shot, new)
    doc.move(-1)
    assert np.array_equal(doc.current(0), plain)
    doc.move(1)
    assert np.array_equal(doc.current(0), shown)
    doc.objects.drawn.clear()
    doc.objects.cache.clear() if hasattr(doc.objects.cache, "clear") else None
    assert np.array_equal(doc.objects.pixels(0, doc.original(0)), shown)
    doc.objects.reset(0, o.id)
    assert np.array_equal(doc.current(0), shot.image)


def test_documents_saved_before_keep_their_look(pages):
    shot, _, new = printed.pair("card")
    doc, o, (plain, shown), _ = swap(shot, new)
    e = next(iter(doc.objects.edits(0).values()))
    for key in ("blend", "spot"):
        e.pop(key)
    assert np.array_equal(doc.objects.pixels(0, doc.original(0)), plain)
    assert not doc.objects.get(0, o.id).blend
    again = assets.save(doc.objects.assets, documents.png(new[:, ::-1].copy()), "b.png")["id"]
    doc.objects.edit(0, o.id, dict(asset=again))
    assert doc.objects.get(0, o.id).blend


def test_grey_pages_stay_grey(pages):
    shot, _, new = printed.pair("newspaper")
    doc = open_page(shot)
    o = find(doc, shot.where)
    key = assets.save(doc.objects.assets, documents.png(new), "n.png")["id"]
    doc.objects.edit(0, o.id, dict(asset=key))
    h, w = shot.image.shape[:2]
    doc.objects.add(0, "image", [[w - 220, 20], [w - 20, 20], [w - 20, 170], [w - 220, 170]], key)
    assert np.ptp(doc.current(0).astype(int), axis=2).max() == 0


def test_no_sliver_of_the_old_picture(pages):
    """A dark tree cut by an edge that is not quite straight leaves nothing, but marks nearby stay."""
    shot, _, _ = printed.pair("orchard")
    q, marks = shot.where, np.zeros(shot.image.shape[:2], np.uint8)
    at = lambda t, down: tuple(int(v) for v in np.round(q[3] * (1 - t) + q[2] * t + (0, down)))
    cv2.line(marks, at(.1, 30), at(.7, 30), 1, 2)
    cv2.line(marks, at(.85, 0), at(.85, 40), 1, 2)  # Starts at the picture and goes on
    shot.image[marks > 0] = 30
    doc, o, (_, shown), _ = swap(shot, np.full((840, 1280, 3), (244, 240, 230), np.uint8))
    level = np.median(shot.image[20:80, 20:-20].reshape(-1, 3), 0)
    around = inside(shown.shape, q, 9) & (cv2.dilate(marks, np.ones((7, 7), np.uint8)) == 0)
    assert ((level - shown).max(2)[around] > 40).sum() == 0
    kept = (marks > 0) & ~inside(shown.shape, q, 10)
    assert kept.sum() > 800 and np.abs(shown.astype(int) - shot.image)[kept].max() < 6


def loose(image, where, period=5.8, angle=30):
    """The share of a dot print that is not in its regular waves."""
    x, y = np.int32(np.mean(where, 0))
    part = image[y-240:y+240, x-240:x+240].astype(np.float32).mean(2)
    f = np.fft.fftfreq(96)
    fy, fx = np.meshgrid(f, f, indexing="ij")
    size, radius, turn = 1 / period, np.hypot(fx, fy), np.arctan2(fy, fx) - np.radians(angle)
    band = (radius > .55 * size) & (radius < 1.3 * size)
    off = np.hypot(radius * np.cos(np.round(turn / (np.pi / 2)) * np.pi / 2 - turn) - size,
                   radius * np.sin(np.round(turn / (np.pi / 2)) * np.pi / 2 - turn))
    window, out = np.outer(np.hanning(96), np.hanning(96)), []
    for i in range(0, 480, 96):
        for j in range(0, 480, 96):
            t = part[i:i+96, j:j+96]
            power = np.abs(np.fft.fft2((t - t.mean()) * window)) ** 2
            out.append(power[band & (off > 2.6 / 96)].sum() / power[band].sum())
    return float(np.mean(out))


def test_worn_copies_lose_dots_at_random(pages):
    shot, ideal, new = printed.pair("recopied")
    _, _, (_, shown), _ = swap(shot, new)
    got, true = loose(shown, shot.where), loose(ideal.image, shot.where)
    assert .7 * true < got < 1.4 * true, (got, true)
    shot, ideal, new = printed.pair("copied")  # A clean copy keeps its regular dots
    _, _, (_, shown), _ = swap(shot, new)
    assert loose(shown, shot.where) < loose(ideal.image, shot.where) + .05


@pytest.mark.parametrize("name", ["phone", "darkpage", "blocky", "moon", "screenshot", "gazette", "neutral"])
def test_marks_by_hand_find_the_true_edge(name):
    """Not a line inside the picture, the card around it or the words below, however the mark is off."""
    shot = printed.pair(name)[0]
    for off in (0, -8, -4, 4, 8):
        grow = np.array([[-off, -off], [off, -off], [off, off], [-off, off]])
        for mark in (shot.where + grow, shot.where + (off, 0), shot.where + (0, off)):
            spot = place.outline(shot.image, mark, True)
            assert np.abs(np.array(spot["quad"]) - shot.where).max() < 1, (off, spot)
            assert abs(spot["radius"] - getattr(shot, "radius", 0)) <= 2 and spot["inner"] is None, (off, spot)


def test_a_mark_is_kept_when_no_edge_is_sure():
    """Better the whole mark covered than remains of the old picture around a line inside it."""
    shot = printed.pair("report")[0]           # Pale squares, and bars far inside
    for off in (0, 4, 8):
        spot = place.outline(shot.image, shot.where + np.array([[-off, -off], [off, -off], [off, off], [-off, off]]), True)
        assert spot is None or np.abs(np.array(spot["quad"]) - shot.where).max() < 10


def test_one_dotted_picture_is_found_whole():
    """Its sky is as pale as the paper, its sea dark: by tone they are two."""
    shot = printed.pair("gazette")[0]
    found = [q for q, _, _ in ContrastRegions().find(shot.image, []) if overlap(q, shot.where) > .5]
    assert len(found) == 1 and np.abs(found[0] - shot.where).max() < 1.5


@pytest.mark.parametrize("name", ["newspaper", "coarse", "moon", "poster", "card"])
def test_a_rule_nearby_is_never_the_edge(name):
    """Column lines, captions' rules: neither a found picture nor one marked by hand may grow to them."""
    shot = printed.pair(name)[0]
    q = np.asarray(shot.where, float)
    u, v = (e / np.hypot(*e) for e in (q[1] - q[0], q[3] - q[0]))
    grow = np.array([-u - v, u - v, u + v, v - u])
    for gap, side, span in ((None, None, None), (6, "bottom", (0, 1)), (6, "left", (0, 1)), (12, "left", (0, 1)),
                            (12, "bottom", (.05, .5)), (18, "bottom", (0, 1))):
        image = printed.ruled(shot, gap, side, span)[0] if gap else shot.image
        for off, loose in ((0, False), (-3, False), (3, False), (0, True), (-8, True), (8, True)):
            spot = place.outline(image, q + grow * off, loose)
            assert np.abs(np.array(spot["quad"]) - q).max() < 1, (gap, side, off, loose, spot)
            assert (spot["inner"] is not None) == (name == "card")


@pytest.mark.parametrize("gap", [6, 12, 18])
def test_a_rule_nearby_is_never_erased(pages, gap):
    shot, ideal, new = printed.pair("newspaper")
    ideal.image, _ = printed.ruled(ideal, gap)
    shot.image, rule = printed.ruled(shot, gap)
    _, _, (_, shown), _ = swap(shot, new)
    assert np.abs(shown.astype(int) - shot.image)[rule].max() < 12
    assert measure(shown, ideal.image, shot.where)["edge"] <= LIMITS["newspaper"][1]  # Clean paper before it


def test_colour_noise_of_a_dim_photo_is_kept(pages):
    shot, ideal, new = printed.pair("dimphone")
    _, _, (_, shown), _ = swap(shot, new)
    middle = inside(shown.shape, shot.where, -20)

    def tinted(image):                         # Colour that changes from pixel to pixel
        fine = image.astype(np.float32) - cv2.GaussianBlur(image.astype(np.float32), (0, 0), 3)
        return np.abs(fine - (fine @ blend.LUMA)[..., None])[middle].mean()
    assert .75 < tinted(shown) / tinted(ideal.image) < 1.25


def test_dark_grey_pictures_do_not_make_the_ink_hazy():
    old = 30 + printed.scenes.dusk(1020, 560) * .88
    shot = printed.slanted(old.astype(np.uint8))
    q = np.float32(shot.where)
    assert blend.study(shot.image, q, place.outline(shot.image, q)).black.max() < 29  # Printed with 22


def test_shadows_get_the_grain_they_had():
    """Dark parts of a photo are rougher than the paper around it."""
    shot = printed.pair("laid")[0]
    q = np.float32(shot.where)
    look = blend.study(shot.image, q, place.outline(shot.image, q))
    rough = [np.std(look.develop(np.full((192, 192, 3), v, np.float32), (96, 128, 0, 0)) @ blend.LUMA) for v in (40, 230)]
    assert rough[0] > 1.8 * rough[1]


def test_a_sharpened_scan_keeps_its_halo(pages):
    """The bright line that sharpening left goes with the old picture, and comes back with the new one."""
    shot, ideal, new = printed.pair("slanted")
    _, _, (_, shown), _ = swap(shot, new)
    band = inside(shown.shape, shot.where, 6) & ~inside(shown.shape, shot.where, 0)
    assert np.abs(shown.astype(float) - ideal.image)[band].mean() < 5.5


def test_no_trace_of_the_old_border(pages):
    """A picture of the paper's own colour must simply vanish, without a hairline."""
    shot, _, _ = printed.pair("magazine")
    doc = open_page(shot)
    o = find(doc, shot.where)
    spot = place.outline(shot.image, o.quad)
    white = blend.study(shot.image, o.quad, spot).white
    assert white.min() > 200
    doc.objects.edit(0, o.id, dict(asset=put(doc, Image.new("RGB", (300, 200), "white"))))
    shown = cv2.GaussianBlur(doc.current(0), (0, 0), 1.5).astype(int)
    band = inside(shown.shape, shot.where, 5) & ~inside(shown.shape, shot.where, -5)
    assert shown.min(2)[band].min() > 185     # A coffee ring crosses the edge


def test_moving_carries_light_and_leaves_no_paper(pages):
    shot = printed.pair("newspaper")[0]
    doc = open_page(shot)
    o = find(doc, shot.where)
    doc.objects.edit(0, o.id, dict(quad=(np.array(o.quad) + [17.3, 23.8]).tolist()))
    shown = doc.current(0)
    deep = inside(shown.shape, shot.where, -12)
    ys, xs = np.nonzero(deep)
    change = shown[ys + 24, xs + 17].astype(int) - shot.image[ys, xs]
    assert np.abs(np.median(change)) <= 3 and np.percentile(np.abs(change), 95) < 12
    x, y = np.array(shot.where)[0] + [30, 8]   # Uncovered paper above the picture
    ours, page = (shown[int(y)-3:int(y)+6, int(x):int(x)+200], shot.image[int(y)-40:int(y)-20, int(x):int(x)+200])
    assert abs(ours.mean() - page.mean()) < 6


def test_logos_keep_their_shape(pages):
    shot = printed.pair("card")[0]
    doc = open_page(shot)
    logo = Image.new("RGBA", (200, 200))
    logo.paste((200, 30, 30, 255), (50, 50, 150, 150))
    h, w = shot.image.shape[:2]
    doc.objects.add(0, "image", [[w - 210, h - 210], [w - 10, h - 210], [w - 10, h - 10], [w - 210, h - 10]],
                    put(doc, logo))
    shown = doc.current(0)
    assert np.array_equal(shown[h-205:h-170, w-200:w-20], shot.image[h-205:h-170, w-200:w-20])
    r, g, b = np.median(shown[h-140:h-80, w-140:w-80].reshape(-1, 3), 0)
    assert r > 150 and g < 90 and b < 90


# PDFs with real pictures --------------------------------------------------------------------

def framed(grey=False):
    """A PDF whose picture has rounded corners stored in its own mask."""
    doc = pdf.open()
    page = doc.new_page(width=300, height=300)
    mask = np.zeros((200, 200), np.uint8)
    cv2.circle(mask, (100, 100), 100, 255, -1)
    image = Image.new("L" if grey else "RGB", (200, 200), 90 if grey else (20, 60, 160))
    if grey:
        page.insert_image(pdf.Rect(50, 50, 250, 250), stream=pdfs.data(image))
    else:
        page.insert_image(pdf.Rect(50, 50, 250, 250), stream=pdfs.data(image), mask=pdfs.data(Image.fromarray(mask)))
    page.insert_text((60, 280), "Words below the picture stay")
    return doc.tobytes()


def test_a_round_picture_stays_round(store):
    doc = store.create(framed(), "round.pdf")
    before = doc.original(0)
    doc.objects.edit(0, "i0", dict(asset=put(doc, Image.new("RGB", (400, 400), (220, 20, 20)))))
    shown, size = doc.current(0), before.shape[1::-1]
    assert np.abs(middle(shown, doc.objects.get(0, "i0").quad, .5) - (220, 20, 20)).max() < 6
    was, now = ((np.ptp(i.astype(int), axis=2) > 60) for i in (before, shown))
    assert (was ^ now).mean() < .004
    other = second(export(doc, "pdf", 0, 95, False)[0], 0, size)
    apart = lambda a, b: (np.abs(a.astype(int) - b).max(2) > 40).mean()
    assert apart(other, shown) < apart(second(doc.objects.base(), 0, size), before) + .001
    assert doc.objects.get(0, "i0").blends
    doc.objects.edit(0, "i0", dict(blend=False))
    assert (np.ptp(doc.current(0).astype(int), axis=2) > 60).sum() > 1.2 * was.sum()


@pytest.mark.parametrize("kind", ["PNG", "JPEG"])
def test_black_only_documents_stay_black_only(store, kind):
    doc = store.create(framed(True), "grey.pdf")
    doc.objects.edit(0, "i0", dict(asset=put(doc, Image.new("RGB", (400, 400), (220, 20, 20)), kind)))
    assert np.ptp(doc.current(0).astype(int), axis=2).max() == 0
    out = pdf.open(stream=export(doc, "pdf", 0, 95, False)[0], filetype="pdf")
    assert [i[5] for i in out[0].get_images() if i[7].startswith("GE")] == ["DeviceGray"]
    doc.objects.edit(0, "i0", dict(blend=False))
    assert np.abs(middle(doc.current(0), doc.objects.get(0, "i0").quad) - (220, 20, 20)).max() < 6


@pytest.mark.parametrize("name,period,angle", [("newspaper", 5.2, 45), ("coarse", 8.4, 45), ("fine", 3.4, 45),
                                               ("copied", 5.8, 30)])
def test_print_dots_are_measured_exactly(name, period, angle):
    shot = printed.pair(name)[0]
    a, b = blend.find_dots(shot.image, np.asarray(shot.where, float), .8).waves[0][0]
    turn = np.degrees(np.arctan2(*np.subtract(shot.where[1], shot.where[0])[::-1]))
    assert 1 / np.hypot(a, b) == pytest.approx(period, rel=.002)
    assert abs((np.degrees(np.arctan2(b, a)) - turn - angle + 45) % 90 - 45) < .3 or \
        abs((np.degrees(np.arctan2(b, a)) - turn + angle + 45) % 90 - 45) < .3


def test_a_saved_screenshot_never_turns_black(store):
    before, _, new = printed.pair("savedshot")
    doc = store.create(documents.png(before.image), "page.png")
    oid = doc.objects.add(0, "region", quad=np.float32(before.where).tolist())
    key = assets.save(doc.objects.assets, documents.png(new), "new.png")["id"]
    with np.errstate(divide="raise", invalid="raise"):
        doc.objects.edit(0, oid, {"asset": key})
        page = doc.current(0)
    x0, y0, x1, y1 = (int(v) for v in blend.bounds(np.float32(before.where)))
    shown = page[y0+4:y1-4, x0+4:x1-4].astype(float)
    want = printed.fit(new, 460, 340)[4:-4, 4:-4].astype(float)
    assert np.abs(cv2.blur(shown, (9, 9)) - cv2.blur(want, (9, 9))).mean() < 4


def test_a_photo_does_not_make_a_screenshot_look_scanned():
    shot = printed.pair("darkshot")[0]
    look = blend.study(shot.image, np.float32(shot.where))
    assert look.clean and look.dots is None
    assert np.ptp(look.white) < 1, "A yellow light in the old photo must not tint the new one"


@pytest.mark.parametrize("name", ["report", "screenshot", "magazine", "matte", "poster", "blocky", "dark", "terrace"])
def test_no_dots_where_none_were_printed(name):
    shot = printed.pair(name)[0]
    assert blend.find_dots(shot.image, np.asarray(shot.where, float), .8) is None
    rng = np.random.default_rng(1)             # A chart stays a chart on a grainy scan
    chart = cv2.GaussianBlur(np.pad(printed.chart(), ((20, 20), (20, 20), (0, 0)), constant_values=245), (0, 0), .8)
    chart = np.clip(chart + rng.normal(0, 3, chart.shape), 0, 255).astype(np.uint8)
    assert blend.find_dots(chart, np.float64([[20, 20], [660, 20], [660, 420], [20, 420]]), .8) is None
