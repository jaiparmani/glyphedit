"""Pictures and drawings in one document: listing, editing, composing and extracting."""
import hashlib
import json
import re
import uuid
import zipfile
from io import BytesIO
from types import SimpleNamespace

import cv2
import numpy as np
import pymupdf as pdf
from PIL import Image
from pypdf.generic import NumberObject, TextStringObject

from engine import MAX_PAGE
from ocr import registry

from . import assets, blend, native, regions
from . import place as places
from .model import FITS, FULL, PageObject, affine, apply, fit_crop, placement, sides, tidy

LABEL = "Edited with GlyphEdit: an image on this page was changed."
MAX_POINTS = 5000


def snug(box):
    """The frame for page pixels: a hair smaller, or viewers smooth them over a pixel more."""
    x0, y0, x1, y1 = box[0] + .002, box[1] + .002, box[2] - .002, box[3] - .002
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _round(quad):
    return [[round(float(v), 3) for v in p] for p in quad]


class Objects:
    """The pictures and drawings of one Document. Callers hold the document's lock."""

    def __init__(self, doc, cache, lists):
        self.doc, self.cache, self.lists = doc, cache, lists
        self.assets = doc.folder / "assets"
        self.drawn = {}                        # Recent pictures as printed on their page

    # Source --------------------------------------------------------------------------------

    def _key(self, *parts):
        return (self.doc.meta["id"], "objects", *parts)

    def base(self):
        """The current PDF without picture edits. An image file is wrapped as one page."""
        doc = self.doc
        if doc.meta["kind"] == "pdf":
            return doc.pdf_bytes()
        path = doc.folder / "wrapped.pdf"
        if not path.exists():
            info, out = doc.page(0), pdf.open()
            k = min(self.scale(0), MAX_PAGE / max(info["width"], info["height"]))
            page = out.new_page(width=info["width"] * k, height=info["height"] * k)
            source = doc.folder / "source.bin"
            data = source.read_bytes() if source.exists() else (doc.folder / "p0.png").read_bytes()
            meta = assets.save(self.assets, data, doc.meta["name"])
            ref = assets.embed(out, self.assets, meta["id"])
            m = native.picture_matrix([[0, 0], [1, 0], [1, 1], [0, 1]], FULL, False, False,
                                      np.array([[page.rect.width, 0, 0], [0, -page.rect.height, 0],
                                                [0, page.rect.height, 1]]),
                                      assets.turn(meta["orientation"]))
            body = out.get_new_xref()
            out.update_object(body, "<<>>")
            numbers = " ".join(f"{v:.6f}" for v in (*m[0, :2], *m[1, :2], *m[2, :2]))
            out.update_stream(body, f"q {numbers} cm /Im0 Do Q".encode())
            page.set_contents(body)
            out.xref_set_key(page.xref, "Resources", f"<</XObject<</Im0 {ref} 0 R>>>>")
            path.write_bytes(out.tobytes(garbage=1))
        return path.read_bytes()

    def _revision(self):
        return self.doc.snapshot["revision"]

    def reader(self):
        return self.cache.get(self._key("reader", self._revision()),
                              lambda: native.reader(self.base()))

    def scale(self, n):
        """PDF points per page pixel."""
        info = self.doc.page(n)
        if "points" in info:
            return info["points"][0] / info["width"]
        longest = max(info["width"], info["height"])
        # Without a stated resolution, use 144 dpi but at least the length of an A4 page.
        return 72 / info["dpi"] if info["dpi"] else max(842, longest / 2) / longest

    def to_page(self, page, n):
        """Matrix from PDF page space to page pixels."""
        info = self.doc.page(n)
        # PyMuPDF's own transformation matrix leaves out the offset of a crop box.
        crop, r = page.cropbox, page.rotation_matrix
        turn = np.array([[r.a, r.b, 0], [r.c, r.d, 0], [r.e, r.f, 1]])
        unit = max(page.rect.width, page.rect.height) / max(crop.width, crop.height)
        m = np.array([[1, 0, 0], [0, -1, 0], [-crop.x0, page.mediabox.y1 - crop.y0, 1]])
        m = m @ np.diag([unit, unit, 1]) @ turn
        return m @ np.diag([info["width"] / page.rect.width, info["height"] / page.rect.height, 1])

    # Listing -------------------------------------------------------------------------------

    def _native(self, n):
        """Every picture the page draws: (Found, quad, crop, turn matrix, digest)."""
        def make():
            # Shared by all pages, and only ever read.
            opened = self.cache.get(self._key("open", self._revision()),
                                    lambda: pdf.open(stream=self.base(), filetype="pdf"))
            page = opened[n]
            to_page = self.to_page(page, n)
            shown = [pdf.Rect(i["bbox"]) * page.rotation_matrix for i in page.get_image_info()]
            k = self.scale(n)
            rows = []
            for f in native.Walker(self.reader(), n).run().found:
                if abs(np.linalg.det(f.ctm[:2, :2])) < 1e-9:
                    continue
                quad, crop, turned = native.upright(f, to_page)
                whole = apply(np.array([[0, 0], [1, 0], [1, 1], [0, 1.]]), f.ctm @ to_page) * k
                box = pdf.Rect(*whole.min(0), *whole.max(0))
                if not any(max(abs(a - b) for a, b in zip(box, s)) < 1.5 for s in shown):
                    continue                   # On a hidden layer or otherwise never drawn
                rows.append((f, quad, crop, turned, native.digest(opened, f.ref) or
                             (hashlib.sha1(f.op[0]["data"]).hexdigest()[:16] if not f.ref else None)))
            return rows
        return self.lists.get(self._key("native", self._revision(), n), make)

    def _rows(self, n):
        """What `_native` returns, for listing only. A photo is its own page, so nothing has to
        be wrapped in a PDF and read back to know that."""
        if self.doc.meta["kind"] != "image":
            return self._native(n)
        w, h = (self.doc.page(n)[k] for k in ("width", "height"))
        photo = SimpleNamespace(id="photo", locked=None, info=dict(width=w, height=h))
        return [(photo, np.array([[0, 0], [w, 0], [w, h], [0, h]], float), FULL, None, None)]

    def _host(self, n, listing=False):
        """The scan behind a page: one picture that covers nearly all of it."""
        info = self.doc.page(n)
        area = info["width"] * info["height"]
        best = None
        for row in self._rows(n) if listing else self._native(n):
            share = cv2.contourArea(np.float32(row[1])) / area
            if share > (.9 if info["mode"] == "image" else .6) and not row[0].locked:
                if best is None or share > best[0]:
                    best = (share, row)
        return best[1] if best else None

    def _file(self, n):
        return self.doc.folder / f"o{n}.json"

    def _found(self, n, look):
        """Pictures seen on a scan, plus those marked by hand. `look` allows slow detection."""
        path = self._file(n)
        saved = json.loads(path.read_text()) if path.exists() else dict(vision=None, manual=[])
        if saved["vision"] is None and look:
            host = self._host(n, listing=True)
            seen = []
            if host is not None:
                # A PDF's own text says nothing about words inside its scan, so read those.
                lines = [r["quad"] for r in self.doc.regions(n) if r["level"] == "line"] \
                    if self.doc.page(n)["mode"] == "image" else \
                    [r.quad for r in registry.get("ocr").read(self.doc.original(n))]
                small = [q for f, q, *_ in self._rows(n) if f.id != host[0].id]
                for quad, sure, kind in registry.get("regions").find(self.doc.original(n), lines):
                    if all(regions.overlap(quad, q) < .5 for q in small):
                        seen.append(dict(id=f"r{len(seen)}", quad=_round(tidy(quad)),
                                         confidence=round(sure, 3), kind=kind))
            saved["vision"] = seen
            path.write_text(json.dumps(saved))
        return saved

    def edits(self, n=None):
        return {k: e for k, e in self.doc.snapshot.get("objects", {}).items()
                if n is None or e["page"] == n}

    def list(self, n, look=True):
        """All pictures and drawings on a page, in stacking order."""
        info, changed = self.doc.page(n), {e["id"]: e for e in self.edits(n).values()}
        host = self._host(n, listing=True)
        out = []
        for f, quad, crop, turned, digest in self._rows(n):
            if host is not None and f.id == host[0].id and (
                    info["mode"] == "image" or self.doc.meta["kind"] == "image"):
                continue                       # The scan itself is the page, not an object on it
            out.append(PageObject(
                f.id, "image", n, _round(quad), "native", f.z, locked=f.locked,
                crop=[round(v, 6) for v in crop], digest=digest, source=dict(f.info)))
        found = self._found(n, look)
        for kind, items in (("vision", found["vision"] or []), ("manual", found["manual"])):
            for r in items:
                w, h = sides(r["quad"])
                size = self._host_pixels(host, r["quad"]) if host is not None else (w, h)
                out.append(PageObject(
                    r["id"], "image", n, r["quad"], kind, len(out), confidence=r["confidence"],
                    kind=r["kind"], source=dict(width=round(size[0]), height=round(size[1]),
                                                format="Scan")))
        for o in out:
            o.base_quad = o.quad
            if o.id in changed:
                self._merge(o, changed.pop(o.id))
        for o in out:
            o.blends = o.type == "image" and (host is not None and o.origin != "native" or
                                              o.origin == "native" and bool(o.asset) and self._matches(n, o))
        for e in changed.values():             # Added pictures and drawings
            if e["origin"] != "added":
                continue
            o = PageObject(e["id"], e["type"], n, e["quad"], "added", len(out))
            self._merge(o, e)
            o.blends = o.type == "image" and host is not None
            if e.get("from"):
                try:
                    source = self._original(*e["from"])
                    o.source, o.digest = source["info"], source["digest"]
                except ValueError:
                    o.locked = "The picture this was copied from is no longer available."
            out.append(o)
        return out

    def pending(self):
        """Scanned pages that have not been searched for pictures yet."""
        return [n for n in range(len(self.doc.meta["pages"]))
                if self._host(n, listing=True) is not None and self._found(n, False)["vision"] is None]

    def others(self, n):
        """Everything else on a page in the same model: the page, vector art, text and notes."""
        info = self.doc.page(n)
        frame = lambda x0, y0, x1, y1: _round([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        edits = {e["region_id"]: e for e in self.doc.edits(n)}
        out = [PageObject("page", "page", n, frame(0, 0, info["width"], info["height"]), "native",
                          locked="Pages can not be changed here.")]
        opened = pdf.open(stream=self.base(), filetype="pdf")
        page, k = opened[n], 1 / self.scale(n)
        for kind, boxes, why in (
                ("vector", page.cluster_drawings(),
                 "Vector art can not be edited yet."),
                ("annotation", [a.rect for a in page.annots() or []],
                 "Notes can not be edited yet.")):
            for i, box in enumerate(boxes):
                b = pdf.Rect(box) * page.rotation_matrix
                out.append(PageObject(f"{kind[0]}{i}", kind, n,
                                      frame(*(v * k for v in b.normalize())), "native", locked=why))
        for r in self.doc.regions(n):
            if r["level"] == "line":
                e = edits.get(r["id"])
                out.append(PageObject(
                    r["id"], "text", n, e["quad"] if e else r["quad"],
                    "native" if r["mode"] == "exact" else "vision", base_quad=r["quad"],
                    modified=e is not None, confidence=r["confidence"],
                    label=e["text"] if e else r["text"]))
        return out

    def _host_pixels(self, host, quad):
        """Resolution of a part of the scan, in the scan's own pixels."""
        f, whole, crop, *_ = host
        w, h = sides(whole)
        a, b = sides(quad)
        return (a / w * f.info["width"] * (crop[2] - crop[0]),
                b / h * f.info["height"] * (crop[3] - crop[1]))

    def _merge(self, o, e):
        o.modified = True
        o.quad, o.crop, o.fit = e["quad"], e["crop"], e["fit"]
        o.flip_h, o.flip_v, o.opacity = e["flip_h"], e["flip_v"], e["opacity"]
        o.visible, o.asset, o.stroke = not e["hidden"], e["asset"], e.get("stroke")
        o.blend = e.get("blend", False)        # Documents saved earlier keep their look
        if e["asset"]:
            meta = assets.read(self.assets, e["asset"])
            o.source = {k: meta[k] for k in ("width", "height", "format", "bytes", "alpha", "dpi",
                                             "name")}

    def get(self, n, oid):
        for o in self.list(n):
            if o.id == oid:
                return o
        raise ValueError("That object is no longer on the page.")

    def everywhere(self, look=False):
        """Pictures on every page, with repeat counts."""
        out = [o for n in range(len(self.doc.meta["pages"])) for o in self.list(n, look)
               if o.type == "image"]
        return self.count(out)

    def count(self, objects):
        """Fill in how often each picture is used in the document."""
        uses = {}
        for n in range(len(self.doc.meta["pages"])):
            for *_, digest in self._rows(n):
                uses[digest] = uses.get(digest, 0) + 1
        for o in objects:
            if o.digest and o.origin == "native":
                o.repeats = uses.get(o.digest, 1)
        return objects

    # Editing -------------------------------------------------------------------------------

    def _guard(self, n):
        """Run the same check as text edits, so photos on an ID can not be swapped."""
        from ocr.documents import Blocked
        self.doc.regions(n)
        if self.doc.meta.get("restricted"):
            raise ValueError("The owner of this PDF does not allow changes.")
        if self.doc.meta["blocked"]:
            raise Blocked(self.doc.meta["blocked"])

    def _aspect(self, o, asset):
        meta = assets.read(self.assets, asset) if asset else o.source
        return meta["width"] / max(1, meta["height"])

    def _checked(self, n, o, values):
        """Merge a request into an object's current state and validate it."""
        info = self.doc.page(n)
        e = dict(id=o.id, page=n, type=o.type, origin=o.origin, quad=o.quad, crop=o.crop,
                 fit=o.fit, flip_h=o.flip_h, flip_v=o.flip_v, opacity=o.opacity,
                 hidden=not o.visible, asset=o.asset, base_quad=o.base_quad, digest=o.digest,
                 blend=o.blend)
        if o.stroke:
            e["stroke"] = o.stroke
        old = self.edits(n).get(f"{n}:{o.id}", {})
        for key in ("from", "patch", "spot", "time"):
            if key in old:
                e[key] = old[key]
        fresh = values.get("asset") is not None and values["asset"] != o.asset
        e.update({k: v for k, v in values.items() if v is not None})
        if fresh and "blend" not in old and values.get("blend") is None:
            e["blend"] = True                  # Changed before blending existed, and now again
        quad = np.asarray(e["quad"], float)
        if quad.shape != (4, 2) or not np.isfinite(quad).all():
            raise ValueError("That box is not valid.")
        quad = tidy(quad)
        if values.get("fit") == "original":    # One picture pixel at the picture's own resolution
            meta = assets.read(self.assets, e["asset"]) if e["asset"] else o.source
            k = 72 / (meta.get("dpi") or 96) / self.scale(n)
            size = np.array([meta["width"], meta["height"]]) * k / sides(quad)
            u, v = (quad[1] - quad[0]) * size[0] / 2, (quad[3] - quad[0]) * size[1] / 2
            c = quad.mean(0)
            quad = np.array([c - u - v, c + u - v, c + u + v, c - u + v])
        elif e["fit"] == "original" and values.get("quad") is not None:
            e["fit"] = "custom"
        limit = 4 * max(info["width"], info["height"])
        if min(sides(quad)) < 1 or max(sides(quad)) > limit or np.abs(quad).max() > limit:
            raise ValueError("That size or position is outside the supported range.")
        if (quad.max(0) < 0).any() or (quad.min(0) > (info["width"], info["height"])).any():
            raise ValueError("Keep part of the object on the page.")
        e["quad"] = _round(quad)
        if e["fit"] not in FITS:
            raise ValueError("Unknown fitting option.")
        if fresh and "crop" not in values and values.get("fit") in (None, "custom"):
            e["fit"] = "cover"
        if e["fit"] != "custom":
            e["crop"] = fit_crop(e["fit"], self._aspect(o, e["asset"]), quad)
        x0, y0, x1, y1 = (float(v) for v in e["crop"])
        if not (x1 - x0 > .001 and y1 - y0 > .001 and max(map(abs, (x0, y0, x1, y1))) < 1000):
            raise ValueError("That crop is empty.")
        if min(x1, 1) <= max(x0, 0) or min(y1, 1) <= max(y0, 0):
            raise ValueError("That crop leaves nothing of the picture.")
        e["crop"] = [round(v, 6) for v in (x0, y0, x1, y1)]
        e["opacity"] = round(min(1., max(0., float(e["opacity"]))), 3)
        if e["asset"]:
            assets.read(self.assets, e["asset"])
        return e

    def edit(self, n, oid, values, everywhere=False):
        """Change one picture, or every use of the same picture."""
        self._guard(n)
        o = self.get(n, oid)
        targets = [(n, o)]
        if everywhere:
            if not o.digest or o.origin != "native":
                raise ValueError("This picture is used only once.")
            targets = [(m, t) for m in range(len(self.doc.meta["pages"]))
                       for t in self.list(m, False) if t.digest == o.digest and
                       t.origin == "native" and not t.locked]
            for m in sorted({m for m, _ in targets}):
                self._guard(m)
            values = {k: v for k, v in values.items() if k != "quad"}
        changed = dict(self.doc.snapshot.get("objects", {}))
        for m, t in targets:
            if t.locked:
                raise ValueError(t.locked)
            e = self._checked(m, t, values)
            if t.origin in ("vision", "manual") and "spot" not in e and e["blend"]:
                e["spot"] = places.outline(self.doc.original(m), t.base_quad, t.origin == "manual")
            if t.origin in ("vision", "manual") and "patch" not in e:
                e["patch"] = self._patch(m, t.base_quad, e.get("spot"))
            changed[f"{m}:{t.id}"] = self._stamp(e)
        self._push(self._label(o, values, len(targets)), n, changed)
        return o.id

    @staticmethod
    def _stamp(e):
        from ocr.documents import now
        return {**e, "time": now()}

    def _patch(self, n, quad, spot=None):
        image = self.doc.original(n)
        pixels, box = blend.cover(image, quad, spot) or regions.cover(image, quad)
        meta = assets.save(self.assets, assets.png(Image.fromarray(pixels, "RGBA")), "cover")
        return dict(asset=meta["id"], box=list(box))

    def _label(self, o, values, count):
        name = "drawing" if o.type == "drawing" else "image"
        many = f" in {count} places" if count > 1 else ""
        if values.get("asset") and values["asset"] != o.asset:
            return f"Replaced {name}{many}"
        if values.get("hidden"):
            return f"Deleted {name}{many}"
        if values.get("blend") is not None and values["blend"] != o.blend:
            return f"{'Blended' if values['blend'] else 'Unblended'} {name}{many}"
        for key, word in (("hidden", "Showed"), ("crop", "Cropped"), ("fit", "Refitted"),
                          ("flip_h", "Flipped"), ("flip_v", "Flipped"), ("opacity", "Faded")):
            if values.get(key) is not None and values[key] != (
                    not o.visible if key == "hidden" else getattr(o, key)) and "quad" not in values:
                return f"{word} {name}{many}"
        if values.get("quad") is not None:
            a, b = np.asarray(o.quad, float), np.asarray(values["quad"], float)
            if np.allclose(a - a.mean(0), b - b.mean(0), atol=.6):
                return f"Moved {name}"
            turn = lambda q: np.degrees(np.arctan2(*(q[1] - q[0])[::-1]))
            return f"Rotated {name}" if abs(turn(a) - turn(b)) > .2 else f"Resized {name}"
        return f"Changed {name}{many}"

    def _push(self, label, n, changed):
        """Compose the page before saving, so a change that can not be drawn is refused."""
        before = {k: v for k, v in self.edits(n).items()}
        after = {k: v for k, v in changed.items() if v["page"] == n}
        self._verify(n, before, after)
        self.doc._push(label, n)
        self.doc.snapshot["objects"] = changed
        self.doc.save()

    def _verify(self, n, before, after):
        """Nothing outside the changed boxes may look different."""
        k = min(1.0, 1100 / max(self.doc.page(n)["width"], self.doc.page(n)["height"]))
        a, b = (self._render(n, e, k).astype(np.int16) for e in (before, after))
        touched = np.zeros(a.shape[:2], np.uint8)
        for key in {*before, *after}:
            if before.get(key) == after.get(key):
                continue
            for e in filter(None, (before.get(key), after.get(key))):
                for quad in self._extent(e):
                    cv2.fillPoly(touched, [np.round(np.asarray(quad, float) * k).astype(np.int32)], 1)
        touched = cv2.dilate(touched, np.ones((9, 9), np.uint8))
        if ((np.abs(a - b).max(2) > 40) & (touched == 0)).sum() > 12:
            raise ValueError("This change would alter other parts of the page, so it was not made.")

    def _swaps(self, e):
        """Whether a new picture simply takes the printed one's place, so its surroundings stay."""
        return bool(e.get("blend") and e.get("asset") and e.get("spot") and not e["hidden"] and
                    e["opacity"] > .999 and min(e["crop"]) > -1e-4 and max(e["crop"]) < 1 + 1e-4 and
                    np.abs(np.subtract(e["quad"], e["base_quad"])).max() < .6 and
                    not assets.read(self.assets, e["asset"])["alpha"])

    def _extent(self, e):
        if self._swaps(e):
            x0, y0, x1, y1 = blend.bounds(e["spot"]["quad"])
            r = 3 * e["spot"]["soft"] + 2
            return [[[x0 - r, y0 - r], [x1 + r, y0 - r], [x1 + r, y1 + r], [x0 - r, y1 + r]]]
        quads = [e["quad"]]
        if e.get("blend"):
            q = np.asarray(e["quad"], float)
            quads.append(q.mean(0) + (q - q.mean(0)) * (1 + 24 / min(sides(q))))
        if e.get("base_quad"):
            quads.append(e["base_quad"])
        if e.get("patch"):
            x0, y0, x1, y1 = e["patch"]["box"]
            quads.append([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        if e.get("stroke"):
            r = e["stroke"]["width"] / 2 + 1
            q = np.asarray(e["quad"], float)
            x0, y0, x1, y1 = *(q.min(0) - r), *(q.max(0) + r)
            quads.append([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        return quads

    def add(self, n, kind, quad=None, asset=None, copy=None, points=None, color="#111111",
            width=3.0, opacity=1.0, fit="contain", blend=True):
        """Add a picture, a copy of one, a drawing, or mark a missed picture on a scan."""
        self._guard(n)
        info = self.doc.page(n)
        changed = dict(self.doc.snapshot.get("objects", {}))
        oid = f"a{uuid.uuid4().hex[:8]}"
        plain = dict(id=oid, page=n, type="image", origin="added", crop=list(FULL), fit="custom",
                     flip_h=False, flip_v=False, opacity=1.0, hidden=False, asset=None,
                     base_quad=None, digest=None, blend=blend)
        if kind == "region":
            return self._mark(n, quad)
        if kind == "drawing":
            p = np.asarray(points or [], float)
            if p.ndim != 2 or p.shape[1] != 2 or not 1 <= len(p) <= MAX_POINTS or \
                    not np.isfinite(p).all():
                raise ValueError("Draw a line first.")
            if not re.fullmatch(r"#[0-9a-fA-F]{6}", color) or not .2 <= width <= 500:
                raise ValueError("Choose a colour and a width.")
            low, high = p.min(0), np.maximum(p.max(0), p.min(0) + 1)
            e = {**plain, "type": "drawing", "opacity": min(1., max(.05, opacity)),
                 "quad": _round([low, [high[0], low[1]], high, [low[0], high[1]]]),
                 "stroke": dict(points=_round(p),
                                box=[*map(float, low), *map(float, high)], color=color,
                                width=float(width))}
            label = "Drew a line"
        elif kind == "copy":
            source = self.get(*copy)
            if source.locked:
                raise ValueError(source.locked)
            old = self.edits(copy[0]).get(f"{copy[0]}:{copy[1]}", {})
            step = .03 * min(info["width"], info["height"])
            e = {**plain, "type": source.type, "crop": source.crop, "fit": source.fit,
                 "flip_h": source.flip_h, "flip_v": source.flip_v, "opacity": source.opacity,
                 "asset": source.asset, "digest": source.digest, "blend": source.blend,
                 "quad": _round(quad if quad is not None else np.asarray(source.quad) + step)}
            if source.stroke:
                e["stroke"] = source.stroke
            elif not source.asset:
                e["from"] = old.get("from") or list(copy)
            label = f"Duplicated {source.type}"
        else:
            meta = assets.read(self.assets, asset)
            o = PageObject(oid, "image", n, quad, "added", crop=list(FULL), asset=asset,
                           source=meta, blend=blend)
            e = {**plain, **self._checked(n, o, dict(quad=quad, asset=asset, fit=fit)),
                 "base_quad": None}
            label = "Added image"
        changed[f"{n}:{oid}"] = self._stamp(e)
        self._push(label, n, changed)
        return oid

    def _mark(self, n, quad):
        if self._host(n) is None:
            raise ValueError("Marking works on scanned pages. This page has separate images.")
        quad = tidy(quad)
        info = self.doc.page(n)
        quad = np.clip(quad, 0, (info["width"], info["height"]))
        if min(sides(quad)) < 8:
            raise ValueError("Mark a larger area.")
        saved = self._found(n, True)
        oid = f"m{uuid.uuid4().hex[:8]}"
        saved["manual"].append(dict(id=oid, quad=_round(quad), confidence=None, kind=None))
        self._file(n).write_text(json.dumps(saved))
        return oid

    def reset(self, n, oid):
        """Undo all changes to one object. Added objects and marks are removed."""
        changed = dict(self.doc.snapshot.get("objects", {}))
        old = changed.pop(f"{n}:{oid}", None)
        saved = self._found(n, False)
        if old is None and any(m["id"] == oid for m in saved["manual"]):
            saved["manual"] = [m for m in saved["manual"] if m["id"] != oid]
            self._file(n).write_text(json.dumps(saved))
            return
        if old is None:
            raise ValueError("This object has not been changed.")
        self._push("Removed added object" if old["origin"] == "added" else "Restored image", n,
                   changed)

    # Composing -----------------------------------------------------------------------------

    def _original(self, n, oid):
        """Where an unedited picture's pixels come from."""
        for f, quad, crop, turned, digest in self._native(n):
            if f.id == oid:
                return dict(found=f, quad=quad, crop=crop, turned=turned, digest=digest,
                            info=dict(f.info), region=None)
        for r in (saved := self._found(n, False))["manual"] + (saved["vision"] or []):
            if r["id"] == oid:
                host = self._host(n)
                size = self._host_pixels(host, r["quad"])
                return dict(found=host[0], quad=np.asarray(r["quad"], float), crop=list(FULL),
                            turned=host[3], digest=None, region=r["quad"], host=host,
                            info=dict(width=round(size[0]), height=round(size[1]), format="Scan"))
        raise ValueError("That object is no longer on the page.")

    def compose(self, opened, n, edits, note=None):
        """Apply edits to a page of an open PyMuPDF document, with an optional visible note."""
        page = opened[n]
        to_page = self.to_page(page, n)
        back = np.linalg.inv(to_page)
        embedded = {}

        def embed(key):
            if key not in embedded:
                embedded[key] = assets.embed(opened, self.assets, key)
            return f"{embedded[key]} 0 R"

        def laid(walker, pixels, box):
            """Page pixels drawn exactly where they belong."""
            m = native.picture_matrix(snug(box), FULL, False, False, back)
            ref = assets.embed_pixels(opened, pixels)
            return [([], b"q"), *drawn(walker, walker.name("/XObject", f"{ref} 0 R"), m), ([], b"Q")]

        def polygon(points):
            return [*native.outline(apply(points, back)), ([], b"W"), ([], b"n")]

        def faded(walker, value):
            if value >= .999:
                return []
            return [([walker.name("/ExtGState", f"<</ca {value:.3f}/CA {value:.3f}>>")], b"gs")]

        def drawn(walker, name, m):
            return [native.cm(m), ([name], b"Do")]

        def new(e, found=None):
            """A new picture for the page: its object, and how it is turned."""
            meta = assets.read(self.assets, e["asset"])
            if found is not None and e.get("blend") and self._colourless(n, found.ref):
                key = "grey", e["asset"]
                if key not in embedded:
                    embedded[key] = assets.embed_grey(opened, self.assets, e["asset"])
                return f"{embedded[key]} 0 R", assets.turn(1)
            return embed(e["asset"]), assets.turn(meta["orientation"])

        def shaped(walker, e, found, into=np.eye(3)):
            """Keep the rounded corners that the old picture had."""
            shape = self._shape(n, found.ref) if found is not None and e.get("blend") and \
                not assets.read(self.assets, e["asset"])["alpha"] else None
            if shape is None:
                return []
            _, crop, turned = native.upright(found, to_page)
            m = native.picture_matrix(e["quad"], crop, False, False, back, turned) @ into
            box = apply(e["quad"], back @ into)
            low, high = box.min(0) - 1, box.max(0) + 1
            form = opened.get_new_xref()
            opened.update_object(form, "<</Type/XObject/Subtype/Form/BBox[{:.3f} {:.3f} {:.3f} {:.3f}]"
                                       "/Group<</S/Transparency/CS/DeviceGray>>/Resources<</XObject"
                                       "<</M {} 0 R>>>>>>".format(*low, *high, shape[1]))
            numbers = " ".join(f"{v:.6f}" for v in (*m[0, :2], *m[1, :2], *m[2, :2]))
            opened.update_stream(form, f"q 1 g {numbers} cm /M Do Q".encode(), new=1)
            return [([walker.name("/ExtGState", f"<</SMask<</S/Luminosity/G {form} 0 R>>>>")], b"gs")]

        def content(walker, e, alpha=1.0, found=None):
            """Instructions for a picture in its frame, from a clean graphics state."""
            if e["origin"] != "native" and self._blends(n, e):
                made = self.rendition(n, e)
                return laid(walker, *made) if made else []
            clip = polygon(e["quad"]) if self._cuts(e["crop"]) or not e["asset"] else []
            start = [([], b"q"), *clip, *faded(walker, alpha * e["opacity"])]
            shape = (e["quad"], e["crop"], e["flip_h"], e["flip_v"])
            if e["asset"]:
                meta = assets.read(self.assets, e["asset"])
                (x0, y0), _, (x1, y1), _ = e["quad"]
                if [x1 - x0, y1 - y0] == [meta["width"], meta["height"]] and x0 % 1 == y0 % 1 == 0:
                    shape = (snug((x0, y0, x1, y1)), *shape[1:])
                ref, turned = new(e, found)
                m = native.picture_matrix(*shape, back, turned)
                return start + shaped(walker, e, found) + \
                    drawn(walker, walker.name("/XObject", ref), m) + [([], b"Q")]
            source = self._original(*(e.get("from") or (n, e["id"])))
            f = source["found"]
            if source["region"] is not None:
                # Region fractions to the scan's fractions, then to the new place.
                page_of = to_page if (e.get("from") or [n])[0] == n else \
                    self.to_page(opened[e["from"][0]], e["from"][0])
                inside = f.ctm @ page_of @ np.linalg.inv(affine(source["region"]))
                m = inside @ placement(*shape) @ back
            else:
                m = native.picture_matrix(*shape, back, source["turned"])
            if f.ref:
                return start + drawn(walker, walker.name("/XObject", f"{f.ref} 0 R"), m) + \
                    [([], b"Q")]
            if (e.get("from") or [n])[0] != n:
                raise ValueError("This picture can only be copied on its own page.")
            return start + [native.cm(m), f.op, ([], b"Q")]

        def masked(found, walker, e):
            """Keep the picture's own mask, moved along with it."""
            quad0, crop0, turned = native.upright(found, to_page)
            whole = affine(quad0)
            shift = to_page @ np.linalg.inv(whole) @ affine(e["quad"]) @ back
            now = found.ctm @ shift
            shape = (e["quad"], e["crop"], e["flip_h"], e["flip_v"])
            if e["asset"]:
                ref, upright = new(e, found)
                m = native.picture_matrix(*shape, back, upright)
                last = ([walker.name("/XObject", ref)], b"Do")
            else:
                m = native.picture_matrix(*shape, back, turned)
                last = found.op
            corners = shaped(walker, e, found, np.linalg.inv(now)) \
                if e["asset"] and walker.state.plain else []
            return [([], b"q"), *polygon(e["quad"]), native.cm(shift), *walker.flat(),
                    *faded(walker, walker.state.alpha * e["opacity"]), *corners,
                    native.cm(m @ np.linalg.inv(now)), last, ([], b"Q")]

        def change(e):
            def draw(found, walker):
                if found.locked:
                    raise ValueError(found.locked)
                if e["hidden"]:
                    return []
                return masked(found, walker, e) if found.masked else \
                    content(walker, e, walker.state.alpha, found)
            return draw

        def over_scan(items):
            def draw(_, walker):
                out = []
                for e in items:                # Cover every old place before drawing anything
                    if self._swaps(e):
                        continue
                    m = native.picture_matrix(snug(e["patch"]["box"]), FULL, False, False, back)
                    out += [([], b"q"), *drawn(walker, walker.name(
                        "/XObject", embed(e["patch"]["asset"])), m), ([], b"Q")]
                for e in items:
                    out += [] if e["hidden"] else content(walker, e)
                return out
            return draw

        def stroke(walker, e):
            s = e["stroke"]
            r, g, b = (int(s["color"][i:i+2], 16) / 255 for i in (1, 3, 5))
            x0, y0, x1, y1 = s["box"]
            into = np.linalg.inv(affine([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
            shape = placement(e["quad"], FULL, e["flip_h"], e["flip_v"])
            p = apply(s["points"], into @ shape @ back)
            grown = np.sqrt(abs(np.linalg.det((into @ shape @ back)[:2, :2])))
            path = [(native._numbers(*p[0]), b"m")]
            path += [(native._numbers(*v), b"l") for v in (p[1:] if len(p) > 1 else p)]
            return [([], b"q"), *faded(walker, e["opacity"]), (native._numbers(r, g, b), b"RG"),
                    (native._numbers(s["width"] * grown), b"w"), ([NumberObject(1)], b"J"),
                    ([NumberObject(1)], b"j"), *path, ([], b"S"), ([], b"Q")]

        def label(walker, message):
            """Real text in the bottom right corner, on a pale strip."""
            info = self.doc.page(n)
            w, h, k = info["width"], info["height"], 1 / self.scale(n)
            size = max(4 * k, min(8 * k, w * .014))
            wide = pdf.get_text_length(message, fontname="helv", fontsize=size)
            if wide > w * .94:
                size, wide = size * w * .94 / wide, w * .94
            x0, y0 = w - wide - size, h - 1.9 * size
            font = walker.name("/Font", "<</Type/Font/Subtype/Type1/BaseFont/Helvetica"
                                        "/Encoding/WinAnsiEncoding>>")
            strip = native.outline(apply([[x0, y0], [w, y0], [w, h], [x0, h]], back))
            at = np.array([[1, 0, 0], [0, -1, 0], [x0 + size / 2, h - .6 * size, 1]]) @ back
            return [([], b"q"), *faded(walker, .88), (native._numbers(1, 1, 1), b"rg"), *strip,
                    ([], b"f"), ([], b"Q"), ([], b"q"), (native._numbers(.2, .2, .2), b"rg"),
                    ([], b"BT"), ([font, *native._numbers(size)], b"Tf"),
                    (native.cm(at)[0], b"Tm"), ([TextStringObject(message)], b"Tj"),
                    ([], b"ET"), ([], b"Q")]

        values = [e for e in edits.values()]
        changes = {e["id"]: change(e) for e in values if e["origin"] == "native"}
        scans = [e for e in values if e["origin"] in ("vision", "manual")]
        after = {self._host(n)[0].id: over_scan(scans)} if scans else {}
        walker = native.Walker(self.reader(), n, changes, after).run()
        missing = {*changes, *after} - {f.id for f in walker.found}
        if missing:
            raise ValueError("A changed picture is no longer on the page.")
        for e in values:
            if e["origin"] == "added" and not e["hidden"]:
                walker.out += stroke(walker, e) if e["type"] == "drawing" else content(walker, e)
        if note:
            walker.out += label(walker, note)
        ref = opened.get_new_xref()
        opened.update_object(ref, "<<>>")
        opened.update_stream(ref, walker.stream())
        page.set_contents(ref)
        opened.xref_set_key(page.xref, "Resources", walker.resource_text())
        return opened

    def _shape(self, n, ref):
        """The object that rounds the corners of a PDF's picture, if it is a simple shape."""
        def make():
            opened = pdf.open(stream=self.base(), filetype="pdf")
            for key in ("SMask", "Mask"):
                kind, value = opened.xref_get_key(ref, key) if ref else ("null", "")
                if kind != "xref":
                    continue
                mask = pdf.Pixmap(opened, int(value.split()[0]))
                solid = np.frombuffer(mask.samples, np.uint8).reshape(mask.height, -1)[:, :mask.width] > 127
                edges = cv2.findContours(solid.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
                # Cut-outs belong to their own picture. Rounded and oval frames belong to the page.
                if .75 < solid.mean() < 1 and len(edges) == 1 and \
                        solid.sum() > .97 * cv2.contourArea(cv2.convexHull(edges[0])):
                    return key, int(value.split()[0])
            return None
        return self.cache.get(self._key("shape", self._revision(), ref), make)

    def _colourless(self, n, ref):
        """Whether a PDF page, and the picture on it, are printed in black only."""
        def make():
            opened = pdf.open(stream=self.base(), filetype="pdf")
            space = pdf.Pixmap(opened, ref).colorspace if ref else None
            page = self.doc.original(n)
            return bool(space is not None and space.n == 1 and
                        (page.max(2).astype(int) - page.min(2)).max() < 4)
        return self.cache.get(self._key("colourless", self._revision(), n, ref), make)

    def _matches(self, n, o):
        ref = next((f.ref for f, *_ in self._native(n) if f.id == o.id), 0)
        return bool(self._shape(n, ref) or self._colourless(n, ref))

    def _blends(self, n, e):
        """Whether a picture is printed into a scan or photo instead of laid on top."""
        if not e.get("blend") or e["type"] != "image" or self._host(n) is None:
            return False
        if e.get("asset"):
            return True
        m, oid = e.get("from") or (n, e["id"])  # A printed picture keeps its look when it moves
        return oid[0] in "rm" and self.doc.page(m)["mode"] == "image"

    def look(self, n, quad, spot, old):
        """How page `n` renders a picture at `quad`."""
        key = json.dumps([_round(quad), spot and spot["quad"], old])
        return self.cache.get(self._key("look", n, key),
                              lambda: blend.study(self.doc.original(n), quad, spot, old,
                                                  None if old else self._printed(n)))

    def _printed(self, n):
        """Where a scan has pictures, which say nothing about its paper."""
        found = self._found(n, False)
        return [r["quad"] for r in (found["vision"] or []) + found["manual"]]

    def rendition(self, n, e):
        """A picture as this page would show it: (RGBA, page box). None when it is off the page."""
        key = json.dumps([n] + [e.get(k) for k in ("quad", "crop", "fit", "flip_h", "flip_v", "opacity",
                                                   "asset", "from", "base_quad", "spot")])
        if key in self.drawn:
            self.drawn[key] = self.drawn.pop(key)
            return self.drawn[key]
        image, spot, base = self.doc.original(n), e.get("spot"), e.get("base_quad")
        if not e["asset"]:
            made = self._carried(n, e)
        elif self._swaps(e):
            made = blend.replace(image, self.look(n, base, spot, True),
                                 assets.picture(self.assets, e["asset"]), e, spot)
        else:
            look = self.look(n, base or e["quad"], spot, base is not None)
            if base is not None:
                look = look.moved(image, e["quad"], self._printed(n))
            shape = e["quad"] if spot is None else \
                blend.mapped(spot["inner"] or spot["quad"], base, e["quad"])
            made = blend.place(shape, look, assets.picture(self.assets, e["asset"]), e, spot, image.shape)
            if spot and spot["inner"]:         # The printed frame moves along
                made = blend.over(made, self._carried(n, {**e, "crop": FULL, "flip_h": False,
                                                          "flip_v": False, "asset": None}, True))
        self.drawn[key] = made
        while len(self.drawn) > 1 and (len(self.drawn) > 24 or sum(
                m[0].nbytes for m in self.drawn.values() if m) > 250e6):
            del self.drawn[next(iter(self.drawn))]
        return made

    def _carried(self, n, e, frame=False):
        """A picture printed on a page, drawn at its new place."""
        m, oid = e.get("from") or (n, e["id"])
        base = e.get("base_quad") or self._original(m, oid)["region"]
        image = self.doc.original(m)
        outline = lambda: places.outline(image, base, oid[0] == "m")
        spot = e["spot"] if "spot" in e else \
            self.cache.get(self._key("spot", m, json.dumps(_round(base))), outline)
        before = blend.paper(image, spot["quad"] if spot else base)
        return blend.carry(image, base, e, spot, before,
                           blend.paper(self.doc.original(n), e["quad"], self._printed(n)), frame)

    @staticmethod
    def _cuts(crop):
        x0, y0, x1, y1 = crop
        return x0 > 1e-4 or y0 > 1e-4 or x1 < 1 - 1e-4 or y1 < 1 - 1e-4

    def _render(self, n, edits, k=1.0):
        """Page pixels with the given picture edits only."""
        info = self.doc.page(n)
        opened = pdf.open(stream=self.base(), filetype="pdf")
        if edits:
            self.compose(opened, n, edits)
        page = opened[n]                       # Read again: its instructions changed
        size = max(1, round(info["width"] * k)), max(1, round(info["height"] * k))
        pix = page.get_pixmap(matrix=pdf.Matrix(size[0] / page.rect.width,
                                                size[1] / page.rect.height),
                              alpha=False, colorspace=pdf.csRGB)
        image = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        return image if (pix.width, pix.height) == size else \
            cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    def pixels(self, n, original, skip=None):
        """The page with picture edits, before text edits on scans are drawn.

        `skip` leaves one object out, for moving it on screen. Pixels of a scan that no edit
        touches are copied from the original.
        """
        edits = self.edits(n)
        if skip is not None:
            edits = dict(edits)
            key, o = f"{n}:{skip}", self.get(n, skip)
            e = dict(edits.get(key) or self._checked(n, o, {}))
            e["hidden"] = True
            if o.origin in ("vision", "manual") and "patch" not in e:
                e["patch"] = self._patch(n, o.base_quad)
            edits[key] = e
        if not edits:
            return original
        exact = self.doc.page(n)["mode"] == "exact"
        shown = self._render(n, edits)
        if exact:
            return shown
        touched = np.zeros(shown.shape[:2], np.uint8)
        exactly = np.zeros_like(touched)
        for e in edits.values():
            if self._swaps(e):                 # Known to the pixel
                pixels, (x0, y0, x1, y1) = self.rendition(n, e)
                exactly[y0:y1, x0:x1] |= (pixels[..., 3] > 0).astype(np.uint8)
                continue
            for quad in self._extent(e):
                cv2.fillPoly(touched, [np.round(np.asarray(quad, float)).astype(np.int32)], 1)
        touched = (cv2.dilate(touched, np.ones((5, 5), np.uint8)) | exactly) > 0
        return np.where(touched[..., None], shown, original)

    # Pixels of one picture ------------------------------------------------------------------

    def picture(self, n, oid, longest=None):
        """The whole source picture, upright, for the screen."""
        o = self.get(n, oid)
        if o.type == "drawing":
            raise ValueError("Drawings have no picture.")
        key = o.asset or json.dumps(self.edits(n).get(f"{n}:{oid}", {}).get("from") or [n, oid])

        def make():
            image = assets.picture(self.assets, o.asset) if o.asset else \
                self._decode(*json.loads(key))
            if longest and max(image.size) > longest:
                image = image.copy()
                image.thumbnail((longest, longest), Image.LANCZOS, reducing_gap=2)
            return image
        return self.cache.get(self._key("picture", key, longest,
                                        None if o.asset else self._revision()), make)

    def _decode(self, n, oid):
        source = self._original(n, oid)
        f = source["found"]
        if source["region"] is not None:
            whole = self._pixels_of(f, source["host"][3], n)
            into = source["host"]
            quad = np.asarray(source["region"], float)
            m = np.linalg.inv(placement(into[1], into[2]))
            points = apply(quad, m) * whole.size
            w, h = source["info"]["width"], source["info"]["height"]
            take = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
                                               np.float32(points))
            return Image.fromarray(cv2.warpPerspective(
                np.asarray(whole.convert("RGB")), take, (max(1, w), max(1, h)),
                flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE))
        return self._pixels_of(f, source["turned"], n)

    def _pixels_of(self, f, turned, n):
        if f.ref:
            opened = pdf.open(stream=self.base(), filetype="pdf")
            pix = pdf.Pixmap(opened, f.ref)
            if pix.colorspace is None:         # A stencil: ink where it paints
                shape = Image.frombytes("L", (pix.width, pix.height), pix.samples)
                image = Image.new("RGBA", shape.size, (0, 0, 0, 255))
                image.putalpha(shape)
            else:
                if pix.colorspace.n != 3 or pix.alpha:
                    pix = pdf.Pixmap(pdf.csRGB, pix)
                image = Image.frombytes("RGBA" if pix.alpha else "RGB", (pix.width, pix.height),
                                        pix.samples)
                kind, value = opened.xref_get_key(f.ref, "SMask")
                if kind == "xref":
                    mask = pdf.Pixmap(opened, int(value.split()[0]))
                    alpha = Image.frombytes("L", (mask.width, mask.height), mask.samples)
                    if alpha.size != image.size:
                        big = max(alpha.width, image.width), max(alpha.height, image.height)
                        image, alpha = image.resize(big), alpha.resize(big)
                    image.putalpha(alpha)
        else:
            image = self._inline(f, n)
        return image.transpose(Image.FLIP_TOP_BOTTOM) if turned[1][1] < 0 else image

    def _inline(self, f, n):
        """Pictures written inside the instructions have no object: draw this one alone."""
        out = pdf.open()
        w, h = f.info["width"], f.info["height"]
        k = min(1, MAX_PAGE / max(w, h))
        page = out.new_page(width=w * k, height=h * k)
        body = out.get_new_xref()
        out.update_object(body, "<<>>")
        made = native.ContentStream(None, None)
        made.operations = [native.cm(np.diag([w * k, h * k, 1.])), f.op]
        out.update_stream(body, made.get_data())
        page.set_contents(body)
        pix = page.get_pixmap(matrix=pdf.Matrix(1 / k, 1 / k), alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    def extract(self, n, oid):
        """The picture as a file: its original bytes when they stand alone."""
        o = self.get(n, oid)
        stem = f"page-{n + 1}-{oid.replace('.', '-')}"
        if o.asset:
            meta = assets.read(self.assets, o.asset)
            ext = {"JPEG": "jpg", "HEIF": "heic"}.get(meta["format"], meta["format"].lower())
            return assets.data(self.assets, o.asset), stem + "." + ext
        source = self._original(*(self.edits(n).get(f"{n}:{oid}", {}).get("from") or (n, oid)))
        f = source["found"]
        if f.ref and source["region"] is None and source["turned"][1][1] > 0:
            opened = pdf.open(stream=self.base(), filetype="pdf")
            plain = opened.xref_get_key(f.ref, "SMask")[0] == "null" and \
                opened.xref_get_key(f.ref, "Mask")[0] == "null" and \
                opened.xref_get_key(f.ref, "Decode")[0] == "null"
            if plain and o.source.get("format") in ("JPEG", "JPEG 2000"):
                raw = opened.extract_image(f.ref)
                if raw and raw["ext"] in ("jpeg", "jpx"):
                    return raw["image"], stem + (".jpg" if raw["ext"] == "jpeg" else ".jp2")
        return assets.png(self.picture(n, oid)), stem + ".png"

    def changes(self, page=None):
        """What was changed, for the record kept in exports."""
        out = []
        for e in self.edits(page).values():
            row = dict(kind="drawing" if e["type"] == "drawing" else "image", page=e["page"] + 1,
                       object=e["id"], box=e["quad"], original_box=e.get("base_quad"),
                       deleted=e["hidden"], time=e["time"], method=e["origin"])
            if e["asset"]:
                meta = assets.read(self.assets, e["asset"])
                row["replacement"] = dict(
                    name=meta["name"], format=meta["format"],
                    sha256=hashlib.sha256(assets.data(self.assets, e["asset"])).hexdigest())
            if e.get("digest"):
                row["original_image"] = e["digest"]
            out.append(row)
        return out

    def archive(self):
        """Every picture in the document, each different one once, as a ZIP."""
        out, seen = BytesIO(), set()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
            for o in self.everywhere(look=False):
                key = o.asset or o.digest or (o.page, o.id)
                if o.type != "image" or key in seen or (o.locked and "hidden" in o.locked):
                    continue
                seen.add(key)
                data, name = self.extract(o.page, o.id)
                z.writestr(name, data)
        if not seen:
            raise ValueError("This document has no images to export.")
        return out.getvalue()
