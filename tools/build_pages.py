"""Pack the Python side of the static site. Called by build_site.sh."""
import json
import os
import shutil
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["GLYPHEDIT_DATA"] = tempfile.mkdtemp()

import numpy as np  # noqa: E402

from ocr import catalog  # noqa: E402

STAMP = (2025, 1, 1, 0, 0, 0)                  # Equal content gives equal files


def pack_code(target):
    files = [ROOT / n for n in ("engine.py", "scan.py", "rebuild.py", "service.py")]
    for package in ("ocr", "objects"):
        files += sorted((ROOT / package).rglob("*.py"))
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as pack:
        def add(name, data):
            pack.writestr(zipfile.ZipInfo(name, STAMP), data, zipfile.ZIP_DEFLATED)
        for path in files:
            add(path.relative_to(ROOT).as_posix(), path.read_bytes())
        add("ocr/engines/hindi.txt", (ROOT / "ocr" / "engines" / "hindi.txt").read_bytes())
        add("bridge.py", (ROOT / "pages" / "bridge.py").read_bytes())
        add("models/characters.txt", (ROOT / "models" / "characters.txt").read_bytes())


def pack_fonts(target):
    paths = sorted(p for p in catalog.BUNDLED.rglob("*") if p.suffix.lower() in (".ttf", ".otf"))
    fonts, metrics = catalog.measure([(str(p), "bundled") for p in paths])
    for font in fonts:
        font.path = Path(font.path).relative_to(catalog.BUNDLED).as_posix()
    index = Path(os.environ["GLYPHEDIT_DATA"]) / "index.npz"
    np.savez(index, metrics=metrics, fonts=json.dumps([f.__dict__ for f in fonts]))

    def plain(info):
        info.uid = info.gid = info.mtime = 0
        info.uname = info.gname = ""
        return info
    licences = sorted(p for p in catalog.BUNDLED.rglob("*.txt"))
    with tarfile.open(target, "w:xz", preset=6) as pack:
        for path in paths + licences:
            pack.add(path, "fonts/" + path.relative_to(catalog.BUNDLED).as_posix(), filter=plain)
        pack.add(index, "fonts/index.npz", filter=plain)
    print(len(fonts), "font faces")
    return fonts


def face(job):
    """One small single-weight web font, for showing the font's name and placing the caret."""
    from fontTools import subset
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    font, target = job
    face = TTFont(catalog.BUNDLED / font.path, recalcTimestamp=False)
    options = subset.Options(layout_features=["*"], notdef_outline=True, hinting=False)
    cutter = subset.Subsetter(options)
    hindi = [*range(0x900, 0x980), 0x200C, 0x200D, 0x25CC, *range(0xA8E0, 0xA900)] if font.devanagari else []
    cutter.populate(unicodes=[32, 160] + [ord(c) for c in catalog.CHARS] + hindi)
    cutter.subset(face)
    if font.axes:
        face = instantiateVariableFont(face, dict(font.axes))
    # Font licences reserve the original names for unmodified files.
    for record in list(face["name"].names):
        if record.nameID in (1, 3, 4, 6, 16):
            face["name"].setName(f"GlyphEdit-{font.id}", record.nameID, record.platformID,
                                 record.platEncID, record.langID)
    face.flavor = "woff2"
    face.save(target / f"{font.id}.woff2")


def target_of(kept, font):
    """Fonts with Hindi letters are kept apart from those cut before Hindi was supported."""
    folder = kept / "hindi" if font.devanagari else kept
    folder.mkdir(exist_ok=True)
    return folder


def pack_faces(target, fonts):
    from concurrent.futures import ProcessPoolExecutor
    # Cutting 300 fonts takes two minutes, so keep them between builds.
    kept = ROOT / ".data" / "faces"
    kept.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max(1, min(6, (os.cpu_count() or 2) - 2))) as pool:
        list(pool.map(face, [(font, target_of(kept, font)) for font in fonts
                            if not (target_of(kept, font) / f"{font.id}.woff2").exists()], chunksize=8))
    target.mkdir(exist_ok=True)
    for font in fonts:
        shutil.copy(target_of(kept, font) / f"{font.id}.woff2", target)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    pack_code(out / "app.zip")
    pack_faces(out / "faces", pack_fonts(out / "fonts.tar.xz"))
