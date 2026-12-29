"""Replacement pictures: checked once, kept as uploaded, embedded without recompression."""
import hashlib
import json
import re
import zlib
from io import BytesIO

import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

MAX_BYTES = 100 * 1024 * 1024
MAX_PIXELS = 80_000_000
# EXIF orientation: 3x3 matrices from upright fractions (y down) to stored fractions.
TURNS = {1: (1, 0, 0, 1, 0, 0), 2: (-1, 0, 0, 1, 1, 0), 3: (-1, 0, 0, -1, 1, 1),
         4: (1, 0, 0, -1, 0, 1), 5: (0, 1, 1, 0, 0, 0), 6: (0, -1, 1, 0, 0, 1),
         7: (0, -1, -1, 0, 1, 1), 8: (0, 1, -1, 0, 1, 0)}

FORMATS = ("PNG", "JPEG", "WEBP")


def heif():
    """Also read HEIC, which is optional. The browser version loads it when it is first needed."""
    global FORMATS
    if "HEIF" not in FORMATS:
        try:
            from pillow_heif import register_heif_opener
        except ImportError:
            return False
        register_heif_opener()
        FORMATS += ("HEIF",)
    return True


heif()


def png(image):
    out = BytesIO()
    image.save(out, "PNG", compress_level=4)
    return out.getvalue()


def turn(orientation):
    a, b, c, d, e, f = TURNS.get(orientation, TURNS[1])
    return np.array([[a, b, 0], [c, d, 0], [e, f, 1]], float)


def _open(data):
    try:
        image = Image.open(BytesIO(data), formats=FORMATS)
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Choose an image under 80 megapixels.")
        image.load()
        return image
    except (UnidentifiedImageError, Image.DecompressionBombError):
        raise ValueError("Choose a PNG, JPEG, WebP or HEIC image.") from None
    except (OSError, SyntaxError):
        raise ValueError("This image is damaged or incomplete.") from None


def _rgb(image):
    """8-bit sRGB pixels and an optional alpha channel."""
    icc = image.info.get("icc_profile")
    alpha = None
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA")
        alpha = image.getchannel("A")
        alpha = None if alpha.getextrema()[0] == 255 else alpha
        image = image.convert("RGB")
    if image.mode.startswith("I"):
        image = Image.fromarray((np.asarray(image).astype(np.float64) / 257).round()
                                .clip(0, 255).astype(np.uint8))
    if icc and image.mode in ("RGB", "CMYK", "L"):
        try:
            image = ImageCms.profileToProfile(image, ImageCms.ImageCmsProfile(BytesIO(icc)),
                                              ImageCms.createProfile("sRGB"), outputMode="RGB")
        except (ImageCms.PyCMSError, OSError, ValueError):
            pass                               # A broken profile: use the plain values
    return image.convert("RGB"), alpha


def save(folder, data, name=""):
    """Store an upload. Returns its description; the same file is stored once."""
    if not data:
        raise ValueError("This image is empty.")
    if len(data) > MAX_BYTES:
        raise ValueError("Choose an image under 100 MB.")
    key = hashlib.sha256(data).hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    image = _open(data)
    dpi = image.info.get("dpi")
    dpi = float(dpi[0]) if dpi and 30 <= float(dpi[0]) <= 2400 else None
    kind, orientation = image.format, 1
    if kind == "JPEG":
        orientation = image.getexif().get(274, 1)
        orientation = orientation if orientation in TURNS else 1
    width, height = image.size
    # A JPEG goes into the PDF byte for byte; its rotation flag becomes part of the matrix.
    direct = kind == "JPEG" and image.mode in ("RGB", "L", "CMYK")
    alpha = None
    if direct:
        info = dict(mode=image.mode, adobe="adobe" in image.info)
        icc = image.info.get("icc_profile")
        if icc and image.mode == "RGB":
            (folder / f"{key}.icc").write_bytes(icc)
            info["icc"] = True
    else:
        image, alpha = _rgb(image)
        info = dict(mode="RGB")
        (folder / f"{key}.rgb").write_bytes(zlib.compress(image.tobytes(), 6))
        if alpha is not None:
            (folder / f"{key}.alpha").write_bytes(zlib.compress(alpha.tobytes(), 6))
    (folder / f"{key}.bin").write_bytes(data)
    upright = (height, width) if orientation > 4 else (width, height)
    meta = dict(id=key, name=re.sub(r"[\x00-\x1f/\\]", "", name)[:120], format=kind, dpi=dpi,
                width=upright[0], height=upright[1], stored=[width, height],
                orientation=orientation, direct=direct, alpha=alpha is not None,
                bytes=len(data), **info)
    path.write_text(json.dumps(meta))
    return meta


def read(folder, key):
    path = folder / f"{key}.json"
    if not re.fullmatch(r"[0-9a-f]{16}", key or "") or not path.exists():
        raise ValueError("That replacement image is no longer available.")
    return json.loads(path.read_text())


def data(folder, key):
    read(folder, key)
    return (folder / f"{key}.bin").read_bytes()


def picture(folder, key):
    """Upright pixels for the screen."""
    image = ImageOps.exif_transpose(_open(data(folder, key))) \
        if read(folder, key)["format"] == "JPEG" else _open(data(folder, key))
    rgb, alpha = _rgb(image)
    if alpha is not None:
        rgb.putalpha(alpha)
    return rgb


def bare(data):
    """A JPEG without place, camera, thumbnail or comment data. The picture data is untouched."""
    out, at = bytearray(data[:2]), 2
    while at + 4 <= len(data) and data[at] == 0xFF:
        kind = data[at + 1]
        if kind == 0xFF:                       # Padding
            at += 1
            continue
        if kind == 0xDA:                       # The picture itself: everything from here on
            return bytes(out) + data[at:]
        end = at + 2 + int.from_bytes(data[at + 2:at + 4], "big")
        # Keep what decides the colours: JFIF, ICC profile and Adobe's transform flag.
        if not (0xE0 <= kind <= 0xEF or kind == 0xFE) or kind in (0xE0, 0xEE) or \
                data[at + 4:end].startswith(b"ICC_PROFILE\0"):
            out += data[at:end]
        at = end
    return data                                # Not laid out as expected: leave it alone


def embed(doc, folder, key):
    """Add a picture to an open PyMuPDF document. Returns its object number."""
    meta = read(folder, key)
    width, height = meta["stored"]

    def add(head, body):
        ref = doc.get_new_xref()
        doc.update_object(ref, f"<</Type/XObject/Subtype/Image/BitsPerComponent 8{head}>>")
        doc.update_stream(ref, body, new=1, compress=0)
        # PyMuPDF drops the filter of a stream it is given ready-made.
        doc.xref_set_key(ref, "Filter", "/DCTDecode" if "/DeviceCMYK" in head or
                         meta["direct"] else "/FlateDecode")
        return ref
    size = f"/Width {width}/Height {height}"
    if meta["direct"]:
        space = {"RGB": "/DeviceRGB", "L": "/DeviceGray", "CMYK": "/DeviceCMYK"}[meta["mode"]]
        if meta.get("icc"):
            profile = doc.get_new_xref()
            doc.update_object(profile, "<</N 3/Alternate/DeviceRGB>>")
            doc.update_stream(profile, (folder / f"{key}.icc").read_bytes(), new=1, compress=1)
            space = f"[/ICCBased {profile} 0 R]"
        invert = "/Decode[1 0 1 0 1 0 1 0]" if meta["mode"] == "CMYK" and meta["adobe"] else ""
        return add(f"{size}/ColorSpace{space}{invert}", bare((folder / f"{key}.bin").read_bytes()))
    mask = ""
    if meta["alpha"]:
        ref = add(f"{size}/ColorSpace/DeviceGray", (folder / f"{key}.alpha").read_bytes())
        mask = f"/SMask {ref} 0 R"
    return add(f"{size}/ColorSpace/DeviceRGB{mask}", (folder / f"{key}.rgb").read_bytes())


def embed_pixels(doc, rgba):
    """Add ready-made page pixels to an open PyMuPDF document. Returns their object number."""
    h, w = rgba.shape[:2]

    def add(head, plane):
        ref = doc.get_new_xref()
        doc.update_object(ref, f"<</Type/XObject/Subtype/Image/BitsPerComponent 8/Width {w}/Height {h}{head}>>")
        doc.update_stream(ref, zlib.compress(np.ascontiguousarray(plane).tobytes(), 1), new=1, compress=0)
        doc.xref_set_key(ref, "Filter", "/FlateDecode")
        return ref
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    mask = "" if alpha.min() == 255 else f"/SMask {add('/ColorSpace/DeviceGray', alpha)} 0 R"
    if (rgb[..., 0] == rgb[..., 1]).all() and (rgb[..., 1] == rgb[..., 2]).all():
        return add(f"/ColorSpace/DeviceGray{mask}", rgb[..., 0])
    return add(f"/ColorSpace/DeviceRGB{mask}", rgb)


def embed_grey(doc, root, key):
    """Add a picture without its colours, for documents printed in black. Returns its number."""
    image, meta = picture(root, key), read(root, key)
    if meta["alpha"] or meta["format"] != "JPEG":
        grey = np.asarray(image.convert("RGBA").convert("LA"))
        return embed_pixels(doc, grey[..., [0, 0, 0, 1]])
    out = BytesIO()
    image.convert("L").save(out, "JPEG", quality=93)
    ref = doc.get_new_xref()
    doc.update_object(ref, "<</Type/XObject/Subtype/Image/BitsPerComponent 8/ColorSpace/DeviceGray"
                           f"/Width {image.width}/Height {image.height}>>")
    doc.update_stream(ref, out.getvalue(), new=1, compress=0)
    doc.xref_set_key(ref, "Filter", "/DCTDecode")
    return ref
