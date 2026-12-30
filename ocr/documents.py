"""Documents on disk: untouched originals, one shared edit history, and compositing."""
import hashlib
import json
import os
import re
import shutil
import threading
import time
import unicodedata
import uuid
from collections import OrderedDict
from dataclasses import asdict, replace
from datetime import datetime, timezone
from io import BytesIO

import cv2
import numpy as np
import pymupdf as pdf
from PIL import Image, ImageOps, UnidentifiedImageError

import service
from engine import MissingLetters
from objects.pages import Objects

from . import geometry as geo
from . import layout, paint, registry, sensitive, shaping
from .catalog import DATA, EQUIVALENTS, catalog
from .interfaces import Style

MAX_BYTES = 100 * 1024 * 1024
MAX_PIXELS = 80_000_000
MAX_PAGES = 200
MAX_HISTORY = 200
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
EXACT_DPI = 200
WORKING = None                                 # Pixels to open images at, where memory is short
CLOSE = .56                                    # Font score that counts as a real match


class Conflict(ValueError):
    """The request clashes with an earlier edit."""


class Blocked(ValueError):
    """Editing is declined for this document."""


class Missing(ValueError):
    pass


class NeedsPassword(ValueError):
    """The PDF is locked and no working password was given."""


class Cache:
    """Small thread-safe store that forgets the least recently used items."""

    def __init__(self, size):
        self.size, self.items, self.lock = size, OrderedDict(), threading.Lock()

    def get(self, key, make):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
        value = make()
        with self.lock:
            self.items[key] = value
            while len(self.items) > self.size:
                self.items.popitem(last=False)
        return value

    def drop(self, prefix):
        with self.lock:
            for key in [k for k in self.items if k[0] == prefix]:
                del self.items[key]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write(path, data):
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    os.replace(part, path)


def png(image):
    ok, data = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError("Could not encode the image.")
    return data.tobytes()


def _smaller(image, most):
    """The file of a picture with at most so many pixels, turned upright."""
    k = (most / (image.width * image.height)) ** .5
    # Rounded down, so that a photo of exactly twice the size is decoded at half size at once.
    size = max(1, int(image.width * k + 1e-6)), max(1, int(image.height * k + 1e-6))
    icc, dpi = image.info.get("icc_profile"), image.info.get("dpi")
    image.draft(None, size)                    # JPEG can skip detail while decoding
    clear = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
    if image.mode == "P" or clear:
        image = image.convert("RGBA" if clear else "RGB")
    exif = image.getexif().get(0x0112)
    if image.size != size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    turn = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
            4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
            6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
            8: Image.Transpose.ROTATE_90}.get(exif)
    if turn is not None:
        image = image.transpose(turn)
    out, more = BytesIO(), {}
    if icc:
        more["icc_profile"] = icc
    try:
        if dpi:
            more["dpi"] = tuple(float(d) * k for d in dpi)
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    if image.mode in ("RGB", "L", "CMYK"):
        image.save(out, "JPEG", quality=97, subsampling=0, **more)
    else:
        image.save(out, "PNG", compress_level=1, exif=b"", **more)
    return out.getvalue()


class Document:
    def __init__(self, folder, meta):
        self.folder, self.meta, self.lock = folder, meta, threading.RLock()
        self.reading = threading.Lock()        # Taken before `lock`, never while holding it
        self.objects = Objects(self, object_cache, list_cache)

    # Creation -------------------------------------------------------------------------------

    @classmethod
    def create(cls, root, data, name, password=None):
        if not data:
            raise ValueError("This file is empty.")
        if len(data) > MAX_BYTES:
            raise ValueError("Choose a file under 100 MB.")
        name = re.sub(r"[\x00-\x1f/\\]", "", os.path.basename(name or ""))[:120] or "Untitled"
        doc_id = uuid.uuid4().hex[:12]
        folder = root / doc_id
        folder.mkdir(parents=True)
        meta = dict(id=doc_id, name=name, created=now(), updated=now(), revisions=0, cursor=0,
                    sha256=hashlib.sha256(data).hexdigest(), blocked=None, pages=[],
                    snapshots=[dict(label="Opened", time=now(), page=0, revision=0, edits={})])
        try:
            if data[:1024].lstrip().startswith(b"%PDF-"):
                cls._from_pdf(folder, meta, data, password)
            else:
                cls._from_image(folder, meta, data)
            doc = cls(folder, meta)
            doc.save()
        except BaseException:                  # Also when the browser has to fetch a library first
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return doc

    @staticmethod
    def _from_image(folder, meta, data):
        try:
            image = Image.open(BytesIO(data), formats=("PNG", "JPEG", "WEBP"))
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Choose an image under 80 megapixels.")
            if WORKING and image.width * image.height > WORKING * 1.05:
                meta["reduced"] = [image.width, image.height]
                data = _smaller(image, WORKING)
                del image
                return Document._from_image(folder, meta, data)
            image.load()
        except UnidentifiedImageError:
            raise ValueError("Choose a PNG, JPEG, WebP or PDF file.") from None
        except Image.DecompressionBombError:
            raise ValueError("Choose an image under 80 megapixels.") from None
        except (OSError, SyntaxError):
            raise ValueError("This image is damaged or incomplete.") from None
        if min(image.size) < 16:
            raise ValueError("This image is too small to edit.")
        dpi = image.info.get("dpi")
        dpi = round(float(dpi[0]), 2) if dpi and 30 <= float(dpi[0]) <= 2400 else None
        meta.update(kind="image", format=image.format)
        icc = image.info.get("icc_profile")
        if image.format == "JPEG":
            ImageOps.exif_transpose(image, in_place=True)
        alpha = None
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            image = image.convert("RGBA")
            alpha = image.getchannel("A")
            alpha = None if alpha.getextrema() == (255, 255) else alpha
        if image.mode in ("I;16", "I;16B", "I;16L", "I"):
            image = Image.fromarray((np.asarray(image).astype(np.float64) / 257).round()
                                    .clip(0, 255).astype(np.uint8))
        if icc and image.mode not in ("RGB", "RGBA", "P"):
            icc = None                         # A grey or CMYK profile does not fit RGB pixels
        if icc:
            write(folder / "profile.icc", icc)
        if alpha is not None:
            alpha.save(folder / "alpha.png")
        width, height = image.size
        pixels = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
        del image, alpha                       # A phone has no room for several copies
        write(folder / "p0.png", png(pixels))
        write(folder / "source.bin", data)
        meta["pages"] = [dict(width=width, height=height, mode="image", dpi=dpi)]

    @staticmethod
    def _from_pdf(folder, meta, data, password=None):
        try:
            doc = pdf.open(stream=data, filetype="pdf")
        except Exception:
            raise ValueError("This PDF is damaged.") from None
        if doc.needs_pass:
            if not password:
                raise NeedsPassword("This PDF needs a password.")
            if not doc.authenticate(password):
                raise NeedsPassword("That password does not open this PDF.")
        if doc.metadata.get("encryption") or doc.is_encrypted:
            if doc.permissions & pdf.PDF_PERM_MODIFY:
                write(folder / "source.bin", data)
                data = doc.tobytes(encryption=pdf.PDF_ENCRYPT_NONE)
                doc = pdf.open(stream=data, filetype="pdf")
            elif password:
                raise ValueError("This password only allows reading. Use the owner password to edit.")
            else:
                meta["restricted"] = True      # Opens, but its pictures can not be changed
        if not 0 < len(doc) <= MAX_PAGES:
            raise ValueError(f"Choose a PDF with 1 to {MAX_PAGES} pages.")
        for page in doc:
            width, height = page.rect.width, page.rect.height
            images = page.get_image_info()
            covered = any((pdf.Rect(i["bbox"]) & page.rect).get_area() > .9 * page.rect.get_area() for i in images)
            # Letters that are little drawings (Type 3) are reported like invisible ones.
            visible = any((s["type"] != 3 or "T3" in s["font"] and not covered) and s["opacity"] and s["chars"]
                          for s in page.get_texttrace())
            dpi = EXACT_DPI if visible else 300.0
            if not visible and len(images) == 1:
                box = pdf.Rect(images[0]["bbox"]) & page.rect
                if box.get_area() > .9 * page.rect.get_area():
                    # A scan: use the picture's own resolution.
                    across = max(images[0]["width"], images[0]["height"])
                    dpi = across / max(pdf.Rect(images[0]["bbox"]).width,
                                       pdf.Rect(images[0]["bbox"]).height) * 72
            dpi = min(dpi, 72 * (60e6 / (width * height)) ** .5)
            dpi = max(dpi, 72 * 16 / min(width, height))
            meta["pages"].append(dict(width=round(width * dpi / 72), height=round(height * dpi / 72),
                                      mode="exact" if visible else "image", dpi=dpi,
                                      points=[width, height]))
        meta.update(kind="pdf", format="PDF")
        write(folder / "r0.pdf", data)

    def save(self):
        self.meta["updated"] = now()
        write(self.folder / "document.json", json.dumps(self.meta).encode())

    # Reading --------------------------------------------------------------------------------

    @property
    def snapshot(self):
        return self.meta["snapshots"][self.meta["cursor"]]

    def page(self, n):
        if not 0 <= n < len(self.meta["pages"]):
            raise Missing("That page does not exist.")
        return self.meta["pages"][n]

    def edits(self, n=None):
        return [e for e in self.snapshot["edits"].values() if n is None or e["page"] == n]

    def version(self, n):
        state = [self.page(n)["mode"], self.edits(n)]
        if self.objects.edits(n):
            state.append(self.objects.edits(n))
        if self.page(n)["mode"] == "exact":
            state.append(self.snapshot["revision"])
        notes = [e for e in self.snapshot.get("notes", {}).values() if e["page"] == n]
        if notes:                              # The export preview shows them
            state.append(notes)
        return hashlib.sha1(json.dumps(state, sort_keys=True).encode()).hexdigest()[:12]

    def public(self):
        m = self.meta
        return dict(
            id=m["id"], name=m["name"], kind=m["kind"], blocked=m["blocked"],
            restricted=m.get("restricted", False), reduced=m.get("reduced"),
            pages=[dict(index=i, width=p["width"], height=p["height"], mode=p["mode"],
                        scale=self.objects.scale(i), version=self.version(i)) for i, p in enumerate(m["pages"])],
            edits=self.edits(), cursor=m["cursor"],
            objects=[dict(id=e["id"], page=e["page"], type=e["type"])
                     for e in self.objects.edits().values()],
            notes=list(self.snapshot.get("notes", {}).values()),
            history=[{k: s[k] for k in ("label", "time", "page")} for s in m["snapshots"]],
            can_undo=m["cursor"] > 0, can_redo=m["cursor"] + 1 < len(m["snapshots"]))

    def pdf_bytes(self, revision=None):
        revision = self.snapshot["revision"] if revision is None else revision
        return (self.folder / f"r{revision}.pdf").read_bytes()

    def original(self, n):
        """The untouched page pixels. Do not write to the result."""
        return pixel_cache.get((self.meta["id"], "original", n), lambda: self._original(n))

    def thumbnail(self, n, width):
        """A small picture of a page, without keeping the full page in memory for it."""
        info = self.page(n)

        def make():
            size = (width, max(1, round(width * info["height"] / info["width"])))
            if info["mode"] == "exact" or self.meta["kind"] == "pdf" and not self.edits(n) \
                    and not self.objects.edits(n):
                if not self.objects.edits(n):
                    revision = self.snapshot["revision"] if info["mode"] == "exact" else 0
                    page = pdf.open(stream=self.pdf_bytes(revision), filetype="pdf")[n]
                    pix = page.get_pixmap(matrix=pdf.Matrix(size[0] / page.rect.width,
                                                            size[1] / page.rect.height),
                                          alpha=False, colorspace=pdf.csRGB)
                    return png(np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3))
            return png(cv2.resize(self.current(n), size, interpolation=cv2.INTER_AREA))
        with self.lock:
            return object_cache.get((self.meta["id"], "thumbnail", n, width, self.version(n)), make)

    def _original(self, n):
        info, path = self.page(n), self.folder / f"p{n}.png"
        if not path.exists():
            write(path, png(self._render(n, 0)))
        stored = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if stored is None or stored.shape[:2] != (info["height"], info["width"]):
            raise ValueError("The stored copy of this page is damaged. Open the file again.")
        image = cv2.cvtColor(stored, cv2.COLOR_BGR2RGB, dst=stored)
        image.setflags(write=False)
        return image

    def _render(self, n, revision):
        info = self.page(n)
        page = pdf.open(stream=self.pdf_bytes(revision), filetype="pdf")[n]
        matrix = pdf.Matrix(info["width"] / page.rect.width, info["height"] / page.rect.height)
        pix = page.get_pixmap(matrix=matrix, alpha=False, colorspace=pdf.csRGB)
        image = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        if image.shape[:2] != (info["height"], info["width"]):
            image = cv2.resize(image, (info["width"], info["height"]), interpolation=cv2.INTER_AREA)
        return image

    # Detection ------------------------------------------------------------------------------

    def detect(self, n, force=False):
        """The regions of a page, reading it first if needed.

        Reading takes seconds. The document stays free meanwhile, so the page can be shown.
        """
        with self.reading:
            with self.lock:
                stored = (self.folder / f"t{n}.json").exists() and not (force and not self.edits(n))
                if stored or self.page(n)["mode"] == "exact":
                    return self.regions(n, force)
                image = self.original(n)
            lines = registry.read(image)
            with self.lock:
                return self.regions(n, force, lines)

    def regions(self, n, force=False, lines=None):
        with self.lock:
            info = self.page(n)
            if info["mode"] == "exact":
                found = self._exact_regions(n)
                if found:
                    return found
                info["mode"] = "image"         # The PDF structure is unsupported: use the pixels
                self.save()
            path = self.folder / f"t{n}.json"
            if path.exists() and not (force and not self.edits(n)):
                return json.loads(path.read_text())
            lines = registry.read(self.original(n)) if lines is None else lines
            found, _ = layout.build(self.original(n), lines)
            write(path, json.dumps(found).encode())
            cache.drop(self.meta["id"])
            model_cache.drop(self.meta["id"])
            self._guard(found)
            return found

    def _exact_regions(self, n):
        revision = self.snapshot["revision"]
        spans, _, width, height = cache.get(
            (self.meta["id"], "spans", n, revision),
            lambda: service.spans(self.pdf_bytes(revision), n))
        info = self.page(n)
        sx, sy = info["width"] / width, info["height"] / height
        found = []
        for span in spans:
            x0, y0, x1, y1 = span["box"]
            quad = [[x0*sx, y0*sy], [x1*sx, y0*sy], [x1*sx, y1*sy], [x0*sx, y1*sy]]
            found.append(dict(id=f"x{span['id']}", level="line", text=span["text"], quad=quad,
                              angle=0.0, confidence=1.0, parent=None, children=[], align="left",
                              mode="exact"))
        self._guard(found)
        return found

    def _guard(self, regions):
        reason = sensitive.check([r["text"] for r in regions if r["level"] == "line"])
        if reason and not self.meta["blocked"]:
            self.meta["blocked"] = reason
            self.save()

    def region(self, n, rid):
        for region in self.regions(n):
            if region["id"] == rid:
                return region
        raise Missing("That text is no longer on the page. Detect text again.")

    # Image editing --------------------------------------------------------------------------

    def _measured(self, n):
        """Every line of a page measured once: ink mask and sources of printed letters."""
        def make():
            image = self.original(n)
            lines = [r for r in self.regions(n) if r["level"] == "line"]
            rows = {}
            for r in lines:
                quad = np.array(r["quad"])
                rows[r["id"]] = (paint.rows_of(image, quad, [(r["text"], quad)], r["sag"]), quad,
                                 r["sag"])
            mask = paint.page_ink(image.shape, [x for found, *_ in rows.values() for x in found])
            return rows, mask
        return cache.get((self.meta["id"], "lines", n), make)

    def prepare(self, n):
        """Measure the page ahead of the first click."""
        with self.lock:
            if self.folder.exists():
                self._measured(n)

    def warm(self, n, rid):
        """Do the slow part of the first preview ahead of it."""
        with self.lock:
            if self.folder.exists():
                model = self.model(n, rid)
                paint.background(self.original(n), model, self._measured(n)[1])
                model.glyphs

    def _reading(self, n, lid):
        """The fonts that could have printed a line, measured once."""
        def make():
            line = self._measured(n)[0][lid][0][0].line
            if not line.words:
                return None
            matcher, fonts = registry.get("fonts"), catalog.offered(self._hindi(n))
            # A page uses few fonts. Once some lines are known, try theirs first and search the
            # whole collection only if none of them fits well.
            if len(seen) >= 3:
                quick = matcher.read(line, [f for f in fonts if f.family in seen], ())
                if quick and quick.fits[0].loss < 3.5 and quick.fits[0].family in good:
                    return quick
            found = matcher.read(line, fonts)
            if found:
                seen.update(f.family for f in found.fits[:6])
                if found.fits[0].loss < 5:
                    good.add(found.fits[0].family)
            return found
        seen, good = cache.get((self.meta["id"], "families", n), lambda: (set(), set()))
        return cache.get((self.meta["id"], "reading", n, lid), make)

    def _hindi(self, n):
        """Whether a page has Hindi, whose fonts then compete for its English lines too."""
        return any(shaping.shaped(r["text"]) for r in self.regions(n))

    def _fonts(self, n, members):
        """Fonts of some lines, with the help of similar lines around them."""
        rows, _ = self._measured(n)
        own = {m["id"] for m in members}
        tall = np.median([geo.size(rows[i][1])[1] for i in own])
        middle = np.mean([rows[i][1].mean(0) for i in own], 0)
        near = sorted((abs(geo.size(quad)[1] / tall - 1) > .12, np.hypot(*(quad.mean(0) - middle)), i)
                      for i, (found, quad, _) in rows.items() if i not in own and found[0].words)
        others = (self._reading(n, i) for off, _, i in near if not off)
        # The longest lines decide on the family. The rest only need a face for each word.
        order = sorted(members, key=lambda m: -len(m["text"]))
        known = {m["id"]: self._reading(n, m["id"]) for m in order[:3]}
        if len(members) > 3:
            likely = {f.family for r in known.values() if r for f in r.fits[:6]}
            fonts = [f for f in catalog.offered(self._hindi(n)) if f.family in likely]
            for m in order[3:]:
                line = rows[m["id"]][0][0].line
                known[m["id"]] = registry.get("fonts").read(line, fonts, likely) \
                    if line.words else None
        return paint.identify([known[m["id"]] for m in members], others)

    def model(self, n, rid):
        def make():
            regions = {r["id"]: r for r in self.regions(n)}
            region = regions.get(rid)
            if region is None:
                raise Missing("That text is no longer on the page. Detect text again.")
            image = self.original(n)
            level, parent = region["level"], regions.get(region["parent"])
            members = [regions[c] for c in region["children"]] if level == "paragraph" else [region]
            place = None
            if level == "word":                # One word says little about a font; its line does
                place = parent["children"].index(rid)
                if len(self._measured(n)[0][parent["id"]][0][0].words) != len(parent["children"]):
                    place = None
            if level == "word" and place is not None:
                matches = [replace(m, faces=[[m.faces[0][place]]])
                           for m in self.model(n, parent["id"]).matches]
            elif level == "word":
                matches = None
            else:
                matches = self._fonts(n, members)
            built = paint.analyse(image, region, [(m["text"], np.array(m["quad"])) for m in members],
                                  matches)
            rows, _ = self._measured(n)
            own = {m["id"] for m in members} | {region["parent"]}
            near = [v for key, v in rows.items() if key not in own]
            built.collect = lambda: paint.harvest(image, built, near)
            return built
        with self.lock:
            return model_cache.get((self.meta["id"], "model", n, rid), make)

    def _related(self, n, rid):
        """Regions that share ink with this one."""
        regions = {r["id"]: r for r in self.regions(n)}
        out, up = set(), regions[rid]["parent"]
        while up:
            out.add(up)
            up = regions[up]["parent"]
        stack = list(regions[rid]["children"])
        while stack:
            child = stack.pop()
            out.add(child)
            stack += regions[child]["children"]
        return out

    def _checked(self, n, rid, text, quad, style):
        """Validate an image edit and fill in defaults."""
        if self.meta["blocked"]:
            raise Blocked(self.meta["blocked"])
        region = self.region(n, rid)
        clash = self._related(n, rid) & set(self._on_page(n))
        if clash:
            raise Conflict("Part of this text is already edited. Restore that edit first.")
        text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
        text = "\n".join(re.sub(r"[^\S\n]+", " ", row).strip() for row in text.split("\n"))
        if len(text) > 5000 or any(not c.isprintable() for c in text if c not in shaping.JOINERS + "\n"):
            raise ValueError("Enter up to 5,000 printable characters.")
        model = self.model(n, rid)
        quad = geo.as_quad(quad if quad is not None else region["quad"])
        info = self.page(n)
        limit = 2 * max(info["width"], info["height"])
        if np.abs(quad).max() > limit:
            raise ValueError("The text box is too far off the page.")
        return region, model, text, quad, Style(**style) if style else model.style

    def _on_page(self, n):
        return {e["region_id"]: e for e in self.edits(n)}

    def _flows(self, n, edits):
        """Split edits into those that stand alone and those that share a line.

        A changed word pushes the words after it along, so all changed words of a line are drawn
        together: {line id: {word index: edit}}. Moved, wrapped or shrunk words stand alone.
        """
        alone, flows = [], {}
        regions = {r["id"]: r for r in self.regions(n)} if edits else {}
        for edit in edits:
            region = regions[edit["region_id"]]
            line = regions.get(region["parent"])
            style = edit["style"]
            if region["level"] == "word" and line and len(line["children"]) > 1 and \
                    "\n" not in edit["text"] and not style["wrap"] and style["fit"] == "none" and \
                    np.allclose(edit["quad"], region["quad"], atol=.05) and \
                    len(self.model(n, line["id"]).rows[0].words) == len(line["children"]):
                flows.setdefault(line["id"], {})[line["children"].index(region["id"])] = edit
            else:
                alone.append(edit)
        return alone, flows

    def _draw(self, n, edits, out):
        """Draw edits onto page pixels. Returns {region id: Painted} for what was drawn."""
        image, (_, avoid) = self.original(n), self._measured(n)
        alone, flows = self._flows(n, edits)
        regions = {r["id"]: r for r in self.regions(n)}
        done = {}

        def place(painted, ids):
            if painted:
                h, w = painted.pixels.shape[:2]
                out[painted.y:painted.y+h, painted.x:painted.x+w] = painted.pixels
                done.update(dict.fromkeys(ids, painted))
        for edit in alone:
            place(paint.paint(image, self.model(n, edit["region_id"]), edit["text"],
                              np.array(edit["quad"]), Style(**edit["style"]), avoid, out),
                  [edit["region_id"]])
        moved = {e["region_id"] for e in alone}
        for lid, words in flows.items():
            model, changes = self.model(n, lid), {}
            for k, edit in words.items():
                own, style = self.model(n, edit["region_id"]).style, Style(**edit["style"])
                same = paint._default(style, self.model(n, edit["region_id"])) and \
                    abs(style.baseline - own.baseline) < .02 and style.texture and style.reuse
                changes[k] = paint.Change(edit["text"], None if same else style,
                                          0.0 if same else style.baseline - own.baseline)
            holes = {i for i, c in enumerate(regions[lid]["children"]) if c in moved}
            place(paint.paint(image, model, None, model.quad, model.style, avoid, out, changes,
                              holes), [e["region_id"] for e in words.values()])
        return done

    def _compose(self, n, edits=None, without=None):
        """The page with edits (the saved ones by default) and what was drawn for them."""
        edits = self.edits(n) if edits is None else edits
        moved = self.objects.edits(n)
        if not edits and not moved and without is None:
            return self.original(n), {}
        key = hashlib.sha1(json.dumps([edits, moved, without],
                                      sort_keys=True).encode()).hexdigest()

        def make():
            out = self.objects.pixels(n, self.original(n), without).copy()
            done = self._draw(n, edits, out) if edits else {}
            out.setflags(write=False)
            return out, done
        return pixel_cache.get((self.meta["id"], "page", n, key), make)

    def current(self, n, without=None):
        """The page as edited, optionally with one picture left out."""
        with self.lock:
            if self.page(n)["mode"] == "exact":
                revision = self.snapshot["revision"]
                state = json.dumps([self.objects.edits(n), without], sort_keys=True)
                return pixel_cache.get(
                    (self.meta["id"], "exact", n, revision, state),
                    lambda: self.objects.pixels(n, None, without)
                    if self.objects.edits(n) or without else self._render(n, revision))
            return self._compose(n, without=without)[0]

    def preview(self, n, rid, text, quad, style):
        with self.lock:
            if self.page(n)["mode"] == "exact":
                raise ValueError("Preview is not available for original PDF text.")
            region, _, text, quad, style = self._checked(n, rid, text, quad, style)
            edit = self._record(n, region, text, quad, style)
            # Compare with the page on screen, which shows the saved version of this edit. Its
            # ink has to go too where the new version no longer covers it.
            shown, before = self._compose(n)
            edits = [e for e in self.edits(n) if e["region_id"] != rid] + [edit]
            page = self.objects.pixels(n, self.original(n), None).copy()
            after = self._draw(n, edits, page)
            mine = after.get(rid)
            parts = [p for p in (mine, before.get(rid)) if p]
            if not parts:
                return None
            x0, y0 = min(p.x for p in parts), min(p.y for p in parts)
            x1 = max(p.x + p.pixels.shape[1] for p in parts)
            y1 = max(p.y + p.pixels.shape[0] for p in parts)
            return paint.Painted(page[y0:y1, x0:x1].copy(), x0, y0, bool(mine and mine.overflow),
                                 mine.reused if mine else 1.0)

    @staticmethod
    def _record(n, region, text, quad, style):
        return dict(region_id=region["id"], page=n, original_text=region["text"], text=text,
                    quad=[[round(float(v), 3) for v in p] for p in quad], style=asdict(style),
                    font=catalog.get(style.font_id).public())

    def typography(self, n, rid):
        with self.lock:
            if self.page(n)["mode"] == "exact":
                raise ValueError("This text uses the PDF's own font.")
            model = self.model(n, rid)
            faces = lambda m: [f for row in m.faces for f in (row if isinstance(row, list) else [row])]
            sure = model.matches[0].score >= CLOSE
            return dict(
                style=asdict(model.style), measured=model.measured, sure=sure,
                mixed=len({f.id for f in faces(model.matches[0])}) > 1,
                matches=[dict(font=m.font.public(), score=round(m.score, 4), style=asdict(m.style),
                              like=EQUIVALENTS.get(m.font.family)) for m in model.matches],
                words=[dict(text=w.text, font=w.face.public()) for r in model.rows for w in r.words])

    # History --------------------------------------------------------------------------------

    def _push(self, label, n, edits=None, revision=None):
        m = self.meta
        last = self.snapshot
        del m["snapshots"][m["cursor"] + 1:]
        m["snapshots"].append(dict(
            label=label, time=now(), page=n,
            revision=last["revision"] if revision is None else revision,
            edits=dict(last["edits"]) if edits is None else edits,
            objects=last.get("objects", {}), notes=last.get("notes", {})))
        if len(m["snapshots"]) > MAX_HISTORY:  # Keep "Opened" as the first entry
            del m["snapshots"][1]
        m["cursor"] = len(m["snapshots"]) - 1
        self.save()

    def edit(self, n, rid, text, quad=None, style=None, stand_in=False):
        with self.lock:
            if self.meta["blocked"]:
                raise Blocked(self.meta["blocked"])
            if self.page(n)["mode"] == "exact":
                return self._edit_exact(n, rid, text, stand_in)
            region, model, text, quad, style = self._checked(n, rid, text, quad, style)
            edits = dict(self.snapshot["edits"])
            edits[f"{n}:{rid}"] = self._record(n, region, text, quad, style) | dict(time=now())
            # Drawing first means that an edit that fails is never saved.
            self._compose(n, [e for e in edits.values() if e["page"] == n])
            self._push(_label(region["text"], text), n, edits)

    @staticmethod
    def set_exact(data, n, target, text, stand_in=False):
        """Edit a PDF's own text. Returns the new file and the font that stood in, if any."""
        from . import standin                  # Needs the font collection, which other pages do not
        try:
            return service.edit(data, n, target, text, None, standin.kerns), None
        except MissingLetters as missing:
            font, same, fit = standin.suggest(data, n, target, missing.letters)
            if not stand_in:
                raise standin.NeedsFont(missing.letters, font, same) from None
            other = dict(file=standin.cut(font, "".join(missing.letters)), fit=fit)
            return service.edit(data, n, target, text, other, standin.kerns), font

    def _edit_exact(self, n, rid, text, stand_in=False):
        if not re.fullmatch(r"x\d+", rid):
            raise Missing("That text is no longer on the page. Detect text again.")
        region = self.region(n, rid)
        data, font = self.set_exact(self.pdf_bytes(), n, int(rid[1:]), text, stand_in)
        self.meta["revisions"] += 1
        number = self.meta["revisions"]
        write(self.folder / f"r{number}.pdf", data)
        self._push(_label(region["text"], text), n, revision=number)
        self.snapshot["exact"] = [region["text"], text]
        if font:
            self.snapshot["fonts"] = {text: f"{font.family} {font.style}"}
        self.save()

    def restore(self, n, rid):
        with self.lock:
            edits = dict(self.snapshot["edits"])
            old = edits.pop(f"{n}:{rid}", None)
            if not old:
                raise Missing("This text has not been edited.")
            self._push(f"Restored “{_short(old['original_text'])}”", n, edits)

    def move(self, step):
        with self.lock:
            target = self.meta["cursor"] + step
            if not 0 <= target < len(self.meta["snapshots"]):
                raise ValueError("Nothing to undo." if step < 0 else "Nothing to redo.")
            self.meta["cursor"] = target
            self.save()


def _short(text):
    text = text.replace("\n", " ")
    return text if len(text) <= 28 else text[:27].rstrip() + "…"


def _label(old, new):
    if not new.strip():
        return f"Removed “{_short(old)}”"
    if new == old:
        return f"Restyled “{_short(old)}”"
    a, b = old.split(), new.split()
    head = 0
    while head < min(len(a), len(b)) and a[head] == b[head]:
        head += 1
    tail = 0
    while tail < min(len(a), len(b)) - head and a[-1-tail] == b[-1-tail]:
        tail += 1
    before, after = " ".join(a[head:len(a)-tail]), " ".join(b[head:len(b)-tail])
    if before and after:
        return f"“{_short(before)}” to “{_short(after)}”"
    return f"Added “{_short(after)}”" if after else f"Removed “{_short(before)}”" if before \
        else f"Rearranged “{_short(old)}”"


# The hosted personal instance has a much smaller memory budget than desktops.
_hosted = os.environ.get("GLYPHEDIT_HOSTED") == "1"
cache = Cache(8 if _hosted else 80)             # Measurements
model_cache = Cache(3 if _hosted else 80)       # Regions with their letters, up to 40 MB each
object_cache = Cache(12 if _hosted else 60)     # Parsed PDFs and thumbnails
list_cache = Cache(5000)                       # Which pictures each page draws
pixel_cache = Cache(2 if _hosted else 12)       # Full pages


class Store:
    def __init__(self, root=None):
        self.root = root or DATA / "documents"
        self.open, self.lock = {}, threading.Lock()

    def create(self, data, name, password=None):
        doc = Document.create(self.root, data, name, password)
        with self.lock:
            self.open[doc.meta["id"]] = doc
        return doc

    def get(self, doc_id):
        if not re.fullmatch(r"[0-9a-f]{12}", doc_id):
            raise Missing("Document not found.")
        with self.lock:
            if doc_id not in self.open:
                path = self.root / doc_id / "document.json"
                if not path.exists():
                    raise Missing("Document not found.")
                self.open[doc_id] = Document(path.parent, json.loads(path.read_text()))
            return self.open[doc_id]

    def tidy(self, age=3600):
        """Remove what interrupted uploads and writes left behind. Documents are never touched."""
        gone, limit = 0, time.time() - age
        for folder in self.root.glob("*"):
            if not re.fullmatch(r"[0-9a-f]{12}", folder.name) or not folder.is_dir():
                continue
            try:
                if not (folder / "document.json").exists():
                    if folder.stat().st_mtime < limit:
                        shutil.rmtree(folder)
                        gone += 1
                    continue
                for part in folder.glob("*.part"):
                    if part.stat().st_mtime < limit:
                        part.unlink()
                        gone += 1
            except OSError:
                continue
        return gone

    def list(self):
        found = []
        for path in self.root.glob("*/document.json"):
            try:
                m = json.loads(path.read_text())
                found.append(dict(id=m["id"], name=m["name"], updated=m["updated"],
                                  pages=len(m["pages"])))
            except (OSError, ValueError, KeyError):
                continue
        return sorted(found, key=lambda d: d["updated"], reverse=True)

    def delete(self, doc_id):
        doc = self.get(doc_id)
        with doc.lock, self.lock:
            shutil.rmtree(doc.folder)
            self.open.pop(doc_id, None)
        for store in (cache, model_cache, pixel_cache, object_cache, list_cache):
            store.drop(doc_id)


store = Store()
