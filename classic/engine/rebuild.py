"""Rebuild the text of an image as a new, fully editable page."""
import pymupdf as pdf

from engine import COPY_LABEL, open_pdf, require


def median(values):
    return sorted(values)[len(values) // 2]


def segments(words):
    """Join words on one line, starting a new piece at each wide gap."""
    lines = {}
    for word in words:
        lines.setdefault(word["line"], []).append(word)
    for line in lines.values():
        line.sort(key=lambda w: w["box"][0])
        height = median([w["box"][3] - w["box"][1] for w in line])
        pieces = [[line[0]]]
        for word in line[1:]:
            if word["box"][0] - pieces[-1][-1]["box"][2] > height * 1.5:
                pieces.append([])
            pieces[-1].append(word)
        yield pieces


def rebuild(data, number, words):
    font = pdf.Font("helv")
    clean = []
    for word in words:
        text = "".join(c for c in word["text"] if c.isprintable() and ord(c) < 256).strip()
        box = pdf.Rect(word["box"])
        if text and not box.is_empty:
            clean.append(dict(text=text, box=list(box), line=word["line"]))
    require(0 < len(clean) <= 5000, "No text was found to rebuild.")
    doc, page = open_pdf(data, number)
    require(not page.rotation, "Rotated pages are view-only.")
    width, height = page.rect.width, page.rect.height

    rows = []
    for pieces in segments(clean):
        sizes, bases = [], []
        for word in sum(pieces, []):
            shapes = [font.glyph_bbox(ord(c)) for c in word["text"]]
            low, high = min(s.y0 for s in shapes), max(s.y1 for s in shapes)
            if high - low > .4:
                size = (word["box"][3] - word["box"][1]) / (high - low)
                sizes.append(size)
                bases.append(word["box"][3] + low * size)
        if sizes:
            # One size and baseline per line removes the tilt and noise of a photo.
            rows.append([median(sizes), median(bases), pieces])
    require(rows, "No text was found to rebuild.")

    # Use one size for lines that are nearly the same size.
    rows.sort(key=lambda r: r[0])
    group = [rows[0]]
    for row in rows[1:] + [None]:
        if row and row[0] <= group[0][0] * 1.18:
            group.append(row)
            continue
        size = round(median([r[0] for r in group]), 1)
        for member in group:
            member[0] = size
        group = [row]

    new = doc.new_page(pno=number, width=width, height=height)
    note = min(max(7, height * .009), width / (pdf.get_text_length(COPY_LABEL, "helv", 1) + 2))
    for size, base, pieces in sorted(rows, key=lambda r: r[1]):
        for i, piece in enumerate(pieces):
            left = piece[0]["box"][0]
            text = " ".join(w["text"] for w in piece)
            limit = pieces[i+1][0]["box"][0] - size * .5 if i + 1 < len(pieces) else width - 2
            fit = min(size, size * (limit - left) / font.text_length(text, size))
            y = min(max(base, fit), height - note * 2.5)
            if fit > 1:
                new.insert_text((left, y), text, fontname="helv", fontsize=fit, color=(.1, .1, .1))
    new.insert_text((note, height - note * .5), COPY_LABEL, fontname="helv", fontsize=note,
                    color=(.3, .3, .3))
    doc.delete_page(number + 1)
    result = doc.tobytes(garbage=3, deflate=True)
    check = open_pdf(result, number)[1]
    require(COPY_LABEL in check.get_text() and not check.get_images(),
            "Could not verify the editable copy.")
    return result
