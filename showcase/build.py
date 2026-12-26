"""Make the pictures and numbers of the showcase page with the real engine.

    python showcase/build.py

Text is found by the real recogniser and edited through the same calls as the editor. Nothing is
retouched. Each result is compared with the same page printed again with the new wording.
"""
import difflib
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("GLYPHEDIT_DATA", str(Path(tempfile.gettempdir()) / "glyphedit-showcase"))
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "tests")]
OUT = HERE / "site" / "img"
# scene: (printed, replacement) inside the line that contains it
CHANGE = dict(guest=("7:00 to 10:30", "6:45 to 11:15"), photocopy=("lighthouse", "boathouse"),
              timetable=("14:20", "13:55"), sign=("Bakery", "Library"), jar=("Honey", "Syrup"),
              shadow=("Travel", "Living"), night=("MARKET", "PARADE"), crumpled=("Coast", "Forest"))


def bundled():
    """Offer only the fonts that come with GlyphEdit, so every computer gives the same result."""
    from ocr import catalog
    catalog.font_dirs = lambda: []


def save(image, name, quality=86):
    from PIL import Image
    Image.fromarray(image).save(OUT / f"{name}.webp", quality=quality, method=6)


def text(name):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import numpy as np
    import scenes
    from ocr import documents, geometry as geo
    from test_visual import compare
    documents.store.root = Path(tempfile.mkdtemp())
    draw, _, _, wording, align = scenes.TEXT[name]
    old, new = CHANGE[name]
    scene, fresh = draw(), draw(*wording)
    doc = documents.store.create(documents.png(scene.image), name + ".png")
    regions = [r for r in doc.detect(0) if r["level"] == "line"]
    truth = " ".join(t.text for t in scene.truth)
    read = " ".join(r["text"] for r in regions)
    plain = lambda s: "".join(s.split())
    region = next((r for r in regions if old in r["text"]), None)
    if region is None:
        return dict(name=name, error="not read", read=read)
    typography = doc.typography(0, region["id"])
    style = {**typography["style"], "align": align}
    before = doc.original(0)
    doc.edit(0, region["id"], region["text"].replace(old, new), None, style)
    after = doc.current(0)
    changed = (after != before).any(2)
    rows, cols = np.flatnonzero(changed.any(1)), np.flatnonzero(changed.any(0))
    box = (max(0, int(cols[0]) - 6), max(0, int(rows[0]) - 6), min(after.shape[1], int(cols[-1]) + 7),
           min(after.shape[0], int(rows[-1]) + 7))
    score, drift = compare(after, fresh.image, box)
    height = geo.size(np.array(region["quad"]))[1]
    for part, image in (("before", before), ("after", after), ("fresh", fresh.image)):
        save(image, f"{name}-{part}")
    # The same close-up three times: the whole line, at the size it has in the picture.
    x0, y0 = np.min(region["quad"], 0)
    x1, y1 = np.max(region["quad"], 0)
    room = .45 * height
    x0, y0 = max(0, int(min(x0, box[0]) - room)), max(0, int(min(y0, box[1]) - room))
    x1, y1 = int(max(x1, box[2]) + room), int(max(y1, box[3]) + room)
    spare = max(0, 6.5 * (y1 - y0) - (x1 - x0)) / 2          # A short entry is shown with its row
    x0, x1 = max(0, int(x0 - spare)), int(x1 + spare)
    for part, image in (("before", before), ("after", after), ("fresh", fresh.image)):
        save(image[y0:y1, x0:x1], f"{name}-{part}-close", 92)
    close = [min(x1, after.shape[1]) - x0, min(y1, after.shape[0]) - y0]
    return dict(name=name, width=after.shape[1], height=after.shape[0], close=close, old=region["text"],
                new=region["text"].replace(old, new), box=box, likeness=round(score, 3),
                shift=round(drift * height, 2), line=round(float(height), 1),
                untouched=round(100 * float((~changed).mean()), 1),
                read=round(100 * difflib.SequenceMatcher(None, plain(truth), plain(read), False).ratio(), 1),
                fonts=[f"{m['font']['family']} {m['font']['style']}" for m in typography["matches"]][:5],
                font=typography["matches"][0]["font"]["family"],
                true=next(t.family for t in scene.truth if old in t.text))


def difference(a, b, sigma=1.5):
    """Mean difference of two pictures in levels out of 255, without their film grain."""
    import cv2
    import numpy as np
    soft = lambda m: cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma)
    return float(np.abs(soft(a) - soft(b)).mean())


def pictures(name):
    """Swap a photo, or take out a drawing, on a crooked scan."""
    import cv2
    import numpy as np
    import scenes
    from ocr import documents
    from objects import assets
    documents.store.root = Path(tempfile.mkdtemp())
    scan = scenes.magazine().image
    doc = documents.store.create(documents.png(scan), name + ".png")
    doc.detect(0)
    found = sorted(doc.objects.list(0), key=lambda o: cv2.contourArea(np.float32(o.quad)))
    drawing, photo = found[0], found[-1]
    if name == "swap":
        key = assets.save(doc.objects.assets, documents.png(scenes.morning()), "morning.png")["id"]
        doc.objects.edit(0, photo.id, dict(asset=key, fit="cover"))
        place = photo.quad
    else:
        doc.objects.edit(0, drawing.id, dict(hidden=True))
        place = drawing.quad
    after = doc.current(0)
    changed = (after != doc.original(0)).any(2)
    save(doc.original(0), f"{name}-before")
    save(after, f"{name}-after")
    x0, y0 = np.min(place, 0).astype(int)
    x1, y1 = np.max(place, 0).astype(int)
    return dict(name=name, kind="picture", width=after.shape[1], height=after.shape[0],
                box=[int(v) for v in (x0, y0, x1, y1)], untouched=round(100 * float((~changed).mean()), 1),
                turn=round(float(np.degrees(np.arctan2(*(np.subtract(*np.array(place)[[1, 0]])[::-1])))), 2))


def brochure(name):
    """Text and a photo in a real PDF, checked with a second PDF engine."""
    import fitz
    import numpy as np
    import pypdfium2
    import scenes
    from objects import assets
    from ocr import documents
    from ocr.export import export
    documents.store.root = Path(tempfile.mkdtemp())
    source = scenes.brochure()
    doc = documents.store.create(source, "coves.pdf")
    for old, new in (("Eleven", "Twelve"), ("October", "September")):
        region = next(r for r in doc.detect(0) if old in r["text"])
        assert region["mode"] == "exact", "Not edited in its own font"
        doc.edit(0, region["id"], region["text"].replace(old, new), stand_in=True)
    photo = next(o for o in doc.objects.list(0) if o.type == "image")
    key = assets.save(doc.objects.assets, documents.png(scenes.morning(840, 560)), "morning.png")["id"]
    doc.objects.edit(0, photo.id, dict(asset=key))
    out = export(doc, "pdf", 0, 95, False)[0]
    draw = lambda data: np.asarray(pypdfium2.PdfDocument(data)[0].render(scale=2.5).to_pil().convert("RGB"))
    fresh = scenes.brochure("Twelve quiet coves", "Open from May until September", scenes.morning(840, 560))
    before, after, ideal = draw(source), draw(out), draw(fresh)
    for part, image in (("before", before), ("after", after), ("fresh", ideal)):
        save(image, f"{name}-{part}")
    text = pypdfium2.PdfDocument(out)[0].get_textpage().get_text_range()
    fonts = lambda data: sorted({f[3].split("+")[-1] for f in fitz.open(stream=data)[0].get_fonts()})
    return dict(name=name, kind="pdf", width=after.shape[1], height=after.shape[0],
                selectable="Twelve quiet coves" in text and "until September" in text and "bench and nobody" in text,
                fonts=fonts(out), same_fonts=fonts(out) == fonts(source),
                difference=round(difference(after, ideal, .01), 2),
                box=[int(v) for v in (0, 0, after.shape[1], after.shape[0])])


def run(name):
    bundled()
    return dict(swap=pictures, remove=pictures, brochure=brochure).get(name, text)(name)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    names = sys.argv[1:] or [*CHANGE, "swap", "remove", "brochure"]
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as pool:
        results = {r["name"]: r for r in pool.map(run, names)}
    path = HERE / "results.json"
    kept = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**kept, **results}, indent=1) + "\n")
    for r in results.values():
        print({k: v for k, v in r.items() if k not in ("width", "height")})
