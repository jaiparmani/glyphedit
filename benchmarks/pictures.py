"""Swap pictures on scans and photos, and compare with the page printed again with the new one.

    python benchmarks/pictures.py [scene,scene] [output folder]

Each sheet shows, from left to right: the page as found, the picture laid on plainly, the picture
blended in, and the page printed again with the new picture (the ideal). Corners are at 4x.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
os.environ.setdefault("GLYPHEDIT_DATA", str(Path(tempfile.gettempdir()) / "glyphedit-pictures"))

import cv2                                                                      # noqa: E402
import numpy as np                                                              # noqa: E402
from PIL import Image                                                           # noqa: E402

import printed                                                                  # noqa: E402
from objects import assets                                                      # noqa: E402
from objects.regions import overlap                                             # noqa: E402
from ocr import catalog, documents, registry                                    # noqa: E402

LUMA = np.float32([.299, .587, .114])


def soft(image, sigma):
    return cv2.GaussianBlur(np.float32(image), (0, 0), sigma)


def lab(image):
    return cv2.cvtColor(np.float32(image) / 255, cv2.COLOR_RGB2LAB)


def inside(shape, where, by=0):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(where).astype(np.int32)], 1)
    kernel = np.ones((2 * abs(by) + 1,) * 2, np.uint8)
    return (cv2.dilate(mask, kernel) if by > 0 else cv2.erode(mask, kernel) if by < 0 else mask) > 0


def measure(image, ideal, where):
    """Colour distance inside and at the edge (dE), and grain and detail as shares of the ideal."""
    middle = inside(image.shape, where, -max(4, int(min(np.ptp(where, 0)) * .03)))
    edge = inside(image.shape, where, 6) & ~inside(image.shape, where, -6)
    away = np.linalg.norm(lab(soft(image, 2)) - lab(soft(ideal, 2)), axis=2)
    fine = lambda m: (np.float32(m) - soft(m, 1.2)) @ LUMA
    calm = np.abs((soft(ideal, 2) - soft(ideal, 6)) @ LUMA) < 1.5
    flat = middle & calm if (middle & calm).sum() > 200 else middle
    ratio = lambda m: float(fine(image)[m].std() / max(.05, fine(ideal)[m].std()))
    near = np.abs(np.float32(image) - np.float32(ideal)).mean(2)
    return dict(inside=round(float(away[middle].mean()), 1), edge=round(float(away[edge].mean()), 1),
                border=round(float(near[edge].mean()), 1), grain=round(ratio(flat), 2), detail=round(ratio(middle), 2))


def sheet(images, where, n=100, z=4):
    """The same places of several images side by side: two corners and the middle."""
    rows, (H, W) = [], images[0].shape[:2]
    q = np.asarray(where)
    for p, size, k in ((q[0], n, z), (q[2], n, z), (q.mean(0), 2 * n, z // 2)):
        x, y = (int(np.clip(v - size / 2, 0, max(0, m - size))) for v, m in zip(p, (W, H)))
        cut = [np.pad(i[y:y+size, x:x+size], ((0, max(0, size - H)), (0, max(0, size - W)), (0, 0)))
               for i in images]
        rows.append(np.hstack([np.pad(cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST),
                                      ((0, 6), (0, 6), (0, 0)), constant_values=255) for c in cut]))
    return np.vstack(rows)


def open_page(shot):
    registry.override("ocr", printed.Truth(shot.truth))
    doc = documents.store.create(documents.png(shot.image), "page.png")
    doc.detect(0)
    return doc


def find(doc, where):
    """The object that covers `where`; marked by hand when the search missed it."""
    size = cv2.contourArea(np.float32(where))
    near = [o for o in doc.objects.list(0) if overlap(o.quad, where) > .7 and
            .6 < cv2.contourArea(np.float32(o.quad)) / size < 1.5]
    if near:
        return max(near, key=lambda o: overlap(o.quad, where))
    marked = where + np.array([[-5, -4], [4, -3], [5, 4], [-3, 5]]) * min(1, np.ptp(where[:, 1]) / 300)
    return doc.objects.get(0, doc.objects.add(0, "region", marked.tolist()))


def swap(shot, new, **more):
    doc = open_page(shot)
    o = find(doc, shot.where)
    key = assets.save(doc.objects.assets, documents.png(new), "new.png")["id"]
    out, spent = [], 0
    for on in (False, True):
        start = time.time()
        doc.objects.edit(0, o.id, dict(asset=key, fit="cover", blend=on, **more))
        out.append(doc.current(0))
        spent = time.time() - start
    return doc, o, out, spent


def main(names, folder):
    catalog.font_dirs = lambda: []             # Fonts do not matter here
    documents.store.root = Path(tempfile.mkdtemp())
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        shot, ideal, new = printed.pair(name)
        doc, o, (plain, blended), spent = swap(shot, new)
        far = ~inside(plain.shape, shot.where, 14)
        print(f"{name:11}{o.origin:7} plain {measure(plain, ideal.image, shot.where)}\n{'':18} "
              f"blend {measure(blended, ideal.image, shot.where)} {spent:.2f} s, "
              f"{int((blended != shot.image).any(2)[far].sum())} pixels changed outside")
        images = [shot.image, plain, blended, ideal.image]
        Image.fromarray(sheet(images, shot.where)).save(folder / f"{name}.png")
        Image.fromarray(np.hstack([cv2.resize(i, None, fx=(k := 640 / i.shape[1]), fy=k, interpolation=cv2.INTER_AREA)
                                   for i in images])).save(folder / f"{name}-page.png")


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] else list(printed.SCENES),
         Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.gettempdir()) / "glyphedit-pictures" / "sheets")
