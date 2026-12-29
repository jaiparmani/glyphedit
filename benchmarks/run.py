"""Measure GlyphEdit against synthetic pages with known text and fonts.

    python benchmarks/run.py type    --split dev       fonts, weights, sizes, baselines, edits
    python benchmarks/run.py ocr     --split heldout   character and word accuracy
    python benchmarks/run.py export  --split heldout   exports, checked with PDFium

`--root PATH` measures another checkout with the same pages, for before and after numbers.
Only bundled fonts are offered to the matcher unless `--system-fonts` is given, so results do
not depend on the computer.
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent


def setup(root, system_fonts):
    sys.path[:0] = [str(root), str(HERE)]
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "2")
    import cv2
    cv2.setNumThreads(2)
    from ocr import catalog
    if not system_fonts:
        catalog.font_dirs = lambda: []
    from ocr import documents
    documents.store.root = Path(tempfile.mkdtemp(prefix="glyphedit-bench-"))


class Truth:
    """Perfect text with slightly loose boxes, so typography is measured on its own."""
    name = "truth"

    def __init__(self, page):
        self.page = page

    def read(self, image):
        import numpy as np
        from ocr.interfaces import OcrLine
        rng = np.random.default_rng(3)
        out = []
        for line in self.page.lines:
            u = line.quad[1] - line.quad[0]
            v = line.quad[3] - line.quad[0]
            tall = np.hypot(*v)
            u, v = u / np.hypot(*u) * tall * .08, v / tall * tall * .08
            loose = line.quad + np.array([-u - v, u - v, u + v, -u + v])
            out.append(OcrLine(line.text, .97, loose + rng.normal(size=(4, 2)) * tall * .02))
        return out


def style_of(typography, region_words, k, catalog):
    """(font, size) that will be used for the k-th word of a region."""
    runs = typography.get("words")
    style = typography["style"]
    if runs and k < len(runs) and len(runs) == len(region_words):
        return catalog.get(runs[k]["font"]["id"]), style
    return catalog.get(style["font_id"]), style


def gray(image):
    import cv2
    return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (0, 0), .6).astype("float64")


def likeness(a, b):
    """Structural similarity of two equal crops, at the best small offset of the whole crop."""
    import cv2
    import numpy as np
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a*a) - ma*ma, blur(b*b) - mb*mb, blur(a*b) - ma*mb
    c1, c2 = 6.5, 58.5
    ssim = ((2*ma*mb + c1) * (2*cov + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    busy = (va + vb) > 60                      # Blank paper would flatter every result
    return float(ssim[busy].mean()) if busy.any() else 1.0


def type_job(job):
    """Measure one page. A crash is counted as a result, not a reason to stop."""
    try:
        return measure_type(job)
    except Exception as exc:
        import pages
        page = pages.make(job[2], job[3])
        return dict(name=page.name, kind=page.kind, quality=page.quality, words=[], edits=[],
                    seconds=[], crash=f"{type(exc).__name__}: {exc}")


def measure_type(job):
    root, system_fonts, split, n = job
    setup(root, system_fonts)
    import numpy as np
    import pages
    from ocr import documents, registry
    from ocr import geometry as geo
    from ocr.catalog import catalog
    page = pages.make(split, n)
    registry.override("ocr", Truth(page))
    doc = documents.store.create(documents.png(page.image), page.name + ".png")
    out = dict(name=page.name, kind=page.kind, quality=page.quality, words=[], edits=[], seconds=[])
    regions = doc.regions(0)
    lines = [r for r in regions if r["level"] == "line"]
    by_id = {r["id"]: r for r in regions}
    rng = np.random.default_rng(n)
    chosen = sorted(rng.permutation(len(page.lines))[:3])

    def judge(level, truth, typography, words, k, quad):
        font, style = style_of(typography, words, k, catalog)
        families = [m["font"]["family"] for m in typography["matches"]]
        matrix = geo.homography(np.array(quad))
        ends = geo.project(matrix, [[0, style["baseline"]], [100, style["baseline"]]])
        u = (ends[1] - ends[0]) / np.hypot(*(ends[1] - ends[0]))
        off = abs(np.array([-u[1], u[0]]) @ (truth.baseline - ends[0]))
        out["words"].append(dict(
            level=level, text=truth.text, family=truth.face.family,
            sure=typography.get("sure"), weight=truth.face.weight,
            italic=truth.face.italic, got=font.family, got_weight=font.weight,
            got_italic=font.italic, top5=families, size=truth.size, got_size=style["size"],
            baseline=float(off)))

    for i in chosen:
        truth = page.lines[i]
        region = next((r for r in lines if r["text"] == truth.text), None)
        if region is None:
            out["words"] += [dict(level="line", text=w.text, missing=True) for w in truth.words]
            continue
        start = time.perf_counter()
        typography = doc.typography(0, region["id"])
        out["seconds"].append(time.perf_counter() - start)
        for k, word in enumerate(truth.words):
            judge("line", word, typography, truth.words, k, region["quad"])
        for k in sorted(rng.permutation(len(truth.words))[:2]):
            if k >= len(region["children"]) or len(re.sub(r"\W", "", truth.words[k].text)) < 3:
                continue
            child = by_id[region["children"][k]]
            if child["text"] == truth.words[k].text:
                judge("word", truth.words[k], doc.typography(0, child["id"]), [None], 0, child["quad"])

    # Replace one word and compare with the page as it would have been printed.
    swaps = [s for s in pages.TEXT[split]["swaps"]]
    if page.kind == "caps":
        swaps = [(a.upper(), b.upper()) for a, b in swaps]
    done = 0
    for old, new in swaps:
        truth = next((l for l in page.lines if any(w.text.strip(":") == old for w in l.words)), None)
        region = truth and next((r for r in lines if r["text"] == truth.text), None)
        if not region or done == 2:
            continue
        done += 1
        source = next(s for s in pages.TEXT[split]["swaps"] if s[0].upper() == old.upper())
        ideal = pages.make(split, n, source)
        want = next(l for l in ideal.lines if any(w.text.strip(":") == new for w in l.words))
        k = next(i for i, w in enumerate(want.words) if w.text.strip(":") == new)
        for level in ("line", "word"):
            target = region if level == "line" else by_id[region["children"][k]] \
                if len(region["children"]) == len(truth.words) else None
            if target is None:
                continue
            text = target["text"].replace(old, new)
            start = time.perf_counter()
            painted = doc.preview(0, target["id"], text, None, None)
            took = time.perf_counter() - start
            edited = page.image.copy()
            h, w = painted.pixels.shape[:2]
            edited[painted.y:painted.y+h, painted.x:painted.x+w] = painted.pixels
            points = np.concatenate([want.quad, truth.quad])
            x0, y0, x1, y1 = geo.bbox(points, edited.shape, 6)
            a, b = gray(edited[y0:y1, x0:x1]), gray(ideal.image[y0:y1, x0:x1])
            wx0, wy0, wx1, wy1 = geo.bbox(want.words[k].quad, edited.shape, 1)
            ink = lambda m: np.clip(np.median(m[y0:y1, x0:x1], (0, 1)) @ [.3, .59, .11] -
                                    m[wy0:wy1, wx0:wx1] @ [.3, .59, .11] - 12, 0, None).sum()
            out["edits"].append(dict(
                level=level, old=old, new=new, line=likeness(a, b),
                word=likeness(gray(edited[wy0:wy1, wx0:wx1]), gray(ideal.image[wy0:wy1, wx0:wx1])),
                ink=float(ink(edited) / max(1, ink(ideal.image))), overflow=painted.overflow,
                seconds=took))
    return out


def distance(a, b):
    """Edit distance of two sequences."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j-1] + 1, last + (x != y))
    return row[-1]


def script(text):
    """"hindi", "mixed" (Hindi with English letters) or "english"."""
    if not re.search("[\u0900-\u097f]", text):
        return "english"
    return "mixed" if re.search("[A-Za-z]", text) else "hindi"


def ocr_job(job):
    root, system_fonts, split, numbers = job
    setup(root, system_fonts)
    import numpy as np
    import pages
    from ocr import documents, registry
    out = []
    engine = registry.get("ocr")
    engine.load()
    for n in numbers:
        page = pages.make(split, n)
        doc = documents.store.create(documents.png(page.image), page.name + ".png")
        start = time.perf_counter()
        lines = [r for r in doc.regions(0) if r["level"] == "line"]
        took = time.perf_counter() - start
        left = [dict(text=unicodedata.normalize("NFC", r["text"]), quad=np.array(r["quad"]))
                for r in lines]
        errors = chars = word_errors = words = 0
        bad, by_line = [], []
        for line in page.lines:                # Pair by position, so reading order is separate
            mid = line.quad.mean(0)
            near = min(left, key=lambda r: np.hypot(*(r["quad"].mean(0) - mid)), default=None)
            tall = np.hypot(*(line.quad[3] - line.quad[0]))
            got = ""
            if near is not None and np.hypot(*(near["quad"].mean(0) - mid)) < max(
                    2 * tall, .5 * np.hypot(*(line.quad[1] - line.quad[0]))):
                got = near["text"]
                left = [r for r in left if r is not near]
            wanted = unicodedata.normalize("NFC", line.text)
            e = distance(wanted, got)
            errors, chars = errors + e, chars + len(line.text)
            word_errors += distance(wanted.split(), got.split())
            words += len(line.text.split())
            by_line.append([script(line.text), len(line.text), e, len(line.text.split()),
                            distance(wanted.split(), got.split())])
            if e:
                bad.append([line.text, got])
        errors += sum(len(r["text"]) for r in left)
        # Reading order: the share of neighbouring lines found in the right order.
        order = {r["text"]: i for i, r in enumerate(lines)}
        known = [order[l.text] for l in page.lines if l.text in order]
        pairs = [a < b for a, b in zip(known, known[1:])]
        out.append(dict(name=page.name, kind=page.kind, quality=page.quality, errors=errors,
                        chars=chars, word_errors=word_errors, words=words, seconds=took, bad=bad,
                        extra=[r["text"] for r in left], lines=by_line, order=[sum(pairs), len(pairs)]))
    return out


def export_job(job):
    root, system_fonts, split, n = job
    setup(root, system_fonts)
    import cv2
    import numpy as np
    import pages
    import pypdfium2
    from PIL import Image
    from ocr import documents, registry
    from ocr.export import export
    page = pages.make(split, n)
    registry.override("ocr", Truth(page))
    result = dict(name=page.name, kind=page.kind, quality=page.quality)
    try:
        doc = documents.store.create(documents.png(page.image), page.name + ".png")
        region = next(r for r in doc.regions(0) if r["level"] == "line")
        doc.edit(0, region["id"], region["text"] + " new")
        shown = doc.current(0)
        png = np.asarray(Image.open(BytesIO(export(doc, "png", 0, 95, False)[0])).convert("RGB"))
        jpeg = np.asarray(Image.open(BytesIO(export(doc, "jpeg", 0, 95, False)[0])).convert("RGB"))
        sheet = pypdfium2.PdfDocument(export(doc, "pdf", 0, 95, False)[0])[0]
        # The picture inside the PDF must be the page itself. A viewer may resample it when drawing,
        # so the drawing is compared softly: that still catches a wrong place, size or colour.
        pictures = [o for o in sheet.get_objects() if o.type == 3]
        stored = np.asarray(pictures[0].get_bitmap(render=False).to_pil().convert("RGB"))
        soft = lambda a: cv2.GaussianBlur(np.asarray(a, np.float32), (0, 0), 2)
        drawn = np.asarray(sheet.render(scale=shown.shape[1] / sheet.get_width()).to_pil().convert("RGB"))
        result.update(
            png=bool(png.shape == shown.shape and np.array_equal(png, shown)),
            jpeg=float(np.abs(jpeg.astype(int) - shown).mean()),
            stored=bool(stored.shape == shown.shape and np.array_equal(stored, shown)),
            pdf=float(np.abs(soft(drawn[:shown.shape[0], :shown.shape[1]]) -
                             soft(shown[:drawn.shape[0], :drawn.shape[1]])).mean()))
        doc.move(-1)
        result["undo"] = bool(np.array_equal(doc.current(0), page.image))
        doc.move(1)
        result["redo"] = bool(np.array_equal(doc.current(0), shown))
        result["ok"] = result["png"] and result["jpeg"] < 3 and result["stored"] and result["pdf"] < 3 and \
            result["undo"] and result["redo"]
    except Exception as exc:
        result.update(ok=False, error=f"{type(exc).__name__}: {exc}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("what", choices=["type", "ocr", "export"])
    parser.add_argument("--split", default="dev", choices=["dev", "heldout", "office", "hindi-dev", "hindi-heldout"])
    parser.add_argument("--root", type=Path, default=HERE.parent)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--system-fonts", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(HERE))
    import pages
    import report
    if args.split == "office" and not pages.families("office"):
        sys.exit("The office pages need fonts that this computer does not have.")
    os.environ.setdefault("GLYPHEDIT_DATA", str(Path(tempfile.gettempdir()) / "glyphedit-bench" /
                                                re.sub(r"\W+", "-", str(args.root.resolve()))))
    root = args.root.resolve()
    numbers = list(range(min(args.limit or 10**6, pages.COUNTS[args.split])))
    # Measure the fonts once, before the workers need them.
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        print(pool.submit(prepare, root, args.system_fonts).result(), "font faces")
    if args.what == "ocr":
        jobs = [(root, args.system_fonts, args.split, numbers[i::min(3, args.jobs)])
                for i in range(min(3, args.jobs))]
        with ProcessPoolExecutor(len(jobs), mp_context=get_context("spawn")) as pool:
            results = [r for part in pool.map(ocr_job, jobs) for r in part]
    else:
        work = dict(type=type_job, export=export_job)[args.what]
        jobs = [(root, args.system_fonts, args.split, n) for n in numbers]
        with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(work, jobs))
    results.sort(key=lambda r: r["name"])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))
    print(report.text(args.what, args.split, results))


def prepare(root, system_fonts):
    setup(root, system_fonts)
    from ocr.catalog import catalog
    return len(catalog.ensure().fonts)


if __name__ == "__main__":
    main()
