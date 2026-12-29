"""Fonts installed on this computer plus the bundled open-source set, with cached metrics."""
import hashlib
import io
import json
import logging
import os
import sys
import threading
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTCollection, TTFont
from PIL import ImageFont

from .interfaces import Font

logging.getLogger("fontTools").setLevel(logging.ERROR)
ROOT = Path(__file__).resolve().parent.parent
BUNDLED = ROOT / "fonts"
DATA = Path(os.environ.get("GLYPHEDIT_DATA", ROOT / ".data"))
VERSION = 6
EM = 256                                       # Size at which glyphs are measured
CHARS = [chr(c) for c in (*range(33, 127), *range(161, 384))] + list("–—‘’“”„…•€™")
CHAR_INDEX = {c: i for i, c in enumerate(CHARS)}
REQUIRED = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,"
WEIGHTS = {300: "Light", 400: "Regular", 500: "Medium", 600: "SemiBold", 700: "Bold", 900: "Black"}
# Bundled fonts made to the measurements of common office fonts, for computers without those.
EQUIVALENTS = {"Tinos": "Times New Roman", "Arimo": "Arial", "Cousine": "Courier New",
               "Courier Prime": "Courier New", "Carlito": "Calibri", "Caladea": "Cambria",
               "Gelasio": "Georgia"}
# Bundled for their Devanagari. Their Latin letters resemble other fonts (Yantramanav has Roboto's),
# so they are not offered on pages without Hindi.
FOR_HINDI = {"Hind", "Mukta", "Martel", "Laila", "Yantramanav", "Tiro Devanagari Hindi", "Eczar"}
FIELDS = 6                                     # advance, x0, x1, top, bottom, area (em units)


def font_dirs():
    if sys.platform == "darwin":
        system = ["/System/Library/Fonts", "/Library/Fonts", "~/Library/Fonts"]
    elif sys.platform == "win32":
        system = [os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")]
    else:
        system = ["/usr/share/fonts", "/usr/local/share/fonts", "~/.fonts", "~/.local/share/fonts"]
    return [Path(d).expanduser() for d in system]


def font_files():
    found = []
    for root, source in [(BUNDLED, "bundled")] + [(d, "system") for d in font_dirs()]:
        if root.is_dir():
            found += [(str(p), source) for p in sorted(root.rglob("*"))
                      if p.suffix.lower() in (".ttf", ".otf", ".ttc", ".otc") and p.is_file()]
    return found


def load(font, size):
    """Open a font at a size, with its variation applied."""
    handle = ImageFont.truetype(font.path, size, index=font.index,
                                layout_engine=ImageFont.Layout.BASIC)
    if font.axes:
        handle.set_variation_by_axes(list(font.axes.values()))
    return handle


def _variants(tt):
    """Yield (label, weight, axes in font order) for a variable font."""
    axes = [(a.axisTag, a.minValue, a.defaultValue, a.maxValue) for a in tt["fvar"].axes]
    spans = {tag: (low, high) for tag, low, _, high in axes}
    weights = [w for w in WEIGHTS if "wght" in spans and
               spans["wght"][0] <= w <= spans["wght"][1]] or [None]
    looks = [("", {})]
    if "opsz" in spans and spans["opsz"][1] >= 24:
        looks.append(("Display", {"opsz": spans["opsz"][1]}))
    if "wdth" in spans and spans["wdth"][0] <= 85:
        looks.append(("Condensed", {"wdth": max(75, spans["wdth"][0])}))
    for label, extra in looks:
        for weight in weights:
            values = {tag: default for tag, _, default, _ in axes} | extra
            if weight:
                values["wght"] = weight
            yield label, weight, values


def inspect(job):
    """Read every usable face in one file. Runs in a worker process."""
    path, source = job
    results = []
    try:
        if path.lower().endswith((".ttc", ".otc")):
            faces = list(enumerate(TTCollection(path, lazy=True).fonts))
        else:
            faces = [(0, TTFont(path, lazy=True))]
    except Exception:
        return results
    for index, tt in faces:
        try:
            cmap = tt.getBestCmap() or {}
            if any(ord(c) not in cmap for c in REQUIRED):
                continue
            name = tt["name"]
            family = name.getDebugName(16) or name.getDebugName(1)
            style = name.getDebugName(17) or name.getDebugName(2) or "Regular"
            if not family or family.startswith(".") or "LastResort" in family:
                continue
            os2, head = tt.get("OS/2"), tt["head"]
            weight = int(getattr(os2, "usWeightClass", 0) or (700 if head.macStyle & 1 else 400))
            weight = weight if weight >= 100 else 400
            italic = bool(head.macStyle & 2) or any(w in style for w in ("Italic", "Oblique"))
            variants = list(_variants(tt)) if "fvar" in tt else [(None, None, None)]
            for label, value, axes in variants:
                shown, heavy = style, weight
                if axes is not None:
                    heavy = int(value or weight)
                    shown = " ".join(filter(None, [
                        label, WEIGHTS.get(heavy, "") if not (italic and heavy == 400) else "",
                        "Italic" if italic else ""])) or "Regular"
                key = f"{os.path.basename(path)}|{index}|{family}|{shown}|{axes}"
                font = Font(hashlib.sha1(key.encode()).hexdigest()[:12], path, index, family,
                            shown, heavy, italic, source, axes, 0x915 in cmap and 0x93f in cmap)
                handle = load(font, EM)
                table = np.full((len(CHARS), FIELDS), np.nan, np.float32)
                for i, char in enumerate(CHARS):
                    if ord(char) not in cmap:
                        continue
                    mask, (dx, dy) = handle.getmask2(char, mode="L", anchor="ls")
                    w, h = mask.size
                    if not w or not h:
                        continue
                    ink = np.asarray(mask, np.uint8).reshape(h, w)
                    rows, cols = np.flatnonzero(ink.max(1) > 127), np.flatnonzero(ink.max(0) > 127)
                    if not len(rows):
                        continue
                    table[i] = (handle.getlength(char), dx + cols[0], dx + cols[-1] + 1,
                                -(dy + rows[0]), -(dy + rows[-1] + 1), ink.sum() / 255 / EM)
                table /= EM
                letters = table[[CHAR_INDEX[c] for c in REQUIRED]]
                if np.isnan(letters).any() or letters[:, 0].min() <= 0:
                    continue
                results.append((font, table))
        except Exception:
            continue                           # Unreadable faces are simply not offered
    return results


def measure(files):
    """Fonts and glyph metrics of (path, source) files, without duplicates."""
    from concurrent.futures import ProcessPoolExecutor      # Not available in browsers
    from multiprocessing import get_context
    workers = max(1, min(6, (os.cpu_count() or 2) - 2))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        found = [r for batch in pool.map(inspect, files, chunksize=4) for r in batch]
    unique = {}
    for font, table in found:                  # Bundled copies come first
        unique.setdefault((font.family, font.style, font.italic, font.weight), (font, table))
    ids, kept = set(), []
    for font, table in unique.values():
        if font.id not in ids:
            ids.add(font.id)
            kept.append((font, table))
    kept.sort(key=lambda f: (f[0].family.lower(), f[0].italic, f[0].weight, f[0].style))
    fonts = [f for f, _ in kept]
    metrics = np.stack([t for _, t in kept])
    return fonts, metrics


class Catalog:
    def __init__(self):
        self._lock = threading.Lock()
        self._ready = False
        self.fonts, self.metrics, self.by_id, self.row = [], None, {}, {}

    def ensure(self):
        with self._lock:
            if not self._ready:
                self._load()
                self._ready = True
        return self

    def _load(self):
        ready = BUNDLED / "index.npz"          # The static site ships its fonts already measured
        if ready.exists():
            with np.load(ready) as saved:
                fonts = [Font(**f) for f in json.loads(str(saved["fonts"]))]
                for font in fonts:
                    font.path = str(BUNDLED / font.path)
                self._set(fonts, saved["metrics"])
            return
        files = font_files()
        stamp = hashlib.sha1(json.dumps(
            [VERSION, [(p, os.stat(p).st_mtime_ns) for p, _ in files]]).encode()).hexdigest()
        cache = DATA / "cache" / "fonts.npz"
        try:
            with np.load(cache) as saved:
                if str(saved["stamp"]) == stamp:
                    self._set([Font(**f) for f in json.loads(str(saved["fonts"]))],
                              saved["metrics"])
                    return
        except (OSError, KeyError, ValueError, TypeError):
            pass
        fonts, metrics = measure(files)
        cache.parent.mkdir(parents=True, exist_ok=True)
        # Several processes may build the cache at once, so each writes its own file.
        part = cache.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part.npz")
        np.savez(part, stamp=stamp, metrics=metrics,
                 fonts=json.dumps([f.__dict__ for f in fonts]))
        os.replace(part, cache)
        self._set(fonts, metrics)

    def _set(self, fonts, metrics):
        self.fonts, self.metrics = fonts, metrics
        self.by_id = {f.id: f for f in fonts}
        self.usual = [f for f in fonts if f.family not in FOR_HINDI]
        self.row = {f.id: i for i, f in enumerate(fonts)}
        self.italic = np.array([f.italic for f in fonts])

    def offered(self, hindi=False):
        """Fonts to compare print with."""
        return self.ensure().fonts if hindi else self.ensure().usual

    def hindi(self):
        """An ordinary Devanagari font, for the usual widths and heights of letters."""
        able = [f for f in self.ensure().fonts if f.devanagari and f.weight == 400 and not f.italic]
        return next((f for f in able if f.family == "Noto Sans Devanagari"), able[0])

    def get(self, font_id):
        font = self.ensure().by_id.get(font_id)
        if not font:
            raise ValueError("That font is no longer available.")
        return font

    def browser_file(self, font):
        """A single static face, for the browser's FontFace."""
        path = Path(font.path)
        if not font.axes and path.suffix.lower() in (".ttf", ".otf"):
            return path
        out = DATA / "cache" / "faces" / f"{font.id}.ttf"
        if not out.exists():
            face = TTFont(font.path, fontNumber=font.index if path.suffix.lower() in
                          (".ttc", ".otc") else -1)
            if font.axes:
                from fontTools.varLib.instancer import instantiateVariableFont
                face = instantiateVariableFont(face, dict(font.axes))
            out.parent.mkdir(parents=True, exist_ok=True)
            buffer = io.BytesIO()
            face.save(buffer)
            part = out.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
            part.write_bytes(buffer.getvalue())
            os.replace(part, out)
        return out


catalog = Catalog()
