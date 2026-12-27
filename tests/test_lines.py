"""Edits of real PDF text, compared with the same page typeset afresh with the new words."""
from io import BytesIO

import numpy as np
import pymupdf as pdf
import pypdfium2
import pytest

import service
from engine import MissingLetters, index, open_pdf
from ocr.catalog import BUNDLED
from ocr.documents import Document
from ocr.export import export
from ocr.standin import kerns
from typeset import BOLD, SANS, SERIF, Font, Sheet

ALL = "".join(chr(c) for c in range(33, 127))


def spans(data, n=0):
    _, page = open_pdf(data, n)
    page.set_rotation(0)
    return index(data, page)[1]


def edit(data, old, new, n=0, **more):
    """Replace part of the line that contains some text."""
    span = next(s for s in spans(data, n) if old in s["text"])
    return service.edit(data, n, span["id"], span["text"].replace(old, new, 1), kerns=kerns, **more)


def pictures(data, n=0, k=3):
    """The page drawn by two independent renderers."""
    pix = pdf.open(stream=data)[n].get_pixmap(matrix=pdf.Matrix(k, k), alpha=False)
    yield np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).astype(float)
    yield np.asarray(pypdfium2.PdfDocument(data)[n].render(scale=k).to_pil().convert("RGB"), float)


def alike(a, b, n=0, share=.02):
    """Both files look the same. `share` is the part of the ink that may differ."""
    for x, y in zip(pictures(a, n), pictures(b, n)):
        assert x.shape == y.shape
        ink = (np.abs(y - np.median(y, (0, 1))).max(2) > 60).sum()
        off = int((np.abs(x - y).max(2) > 100).sum())
        assert off <= ink * share, f"{off} of {ink} pixels differ"


def text(data, n=0):
    return " ".join(pdf.open(stream=data)[n].get_text().split())


def one(line, kind="wide", size=20, state="", at="40 200 Td", letters=ALL, path=SERIF, rotation=0, after="", **options):
    sheet = Sheet()
    font = Font(sheet, "F", path, letters, kind, **options)
    sheet.page(f"BT {state} /F {size} Tf {at} {font.tj(line)} ET {after}", [font], rotation=rotation)
    return sheet.bytes()


@pytest.mark.parametrize("old,new", [
    ("Tomorrow", "Tuesday"), ("evening", "at night"), ("Avenue", "Way"), ("7.45", "11.15"), ("at the", "near the"),
    ("Tomorrow evening", "Now"), ("7.45", "7.45, Very")])
@pytest.mark.parametrize("kind", ["wide", "simple"])
def test_pair_spacing(kind, old, new):
    line = "Tomorrow evening at the Avenue, 7.45"
    alike(edit(one(line, kind), old, new), one(line.replace(old, new), kind), share=.005)


@pytest.mark.parametrize("state", [
    "1.5 Tc", "82 Tz", "120 Tz 0.7 Tc", "4 Tw", "5 Ts", "2 Tr 0.4 w 0 0.8 0.9 0.1 k 0.9 0.2 0 0.2 K", "0.2 0.4 0.7 rg",
    "1 Tr 0.5 w"])
def test_text_state_is_kept(state):
    line = "Water levels at Tern Quay"
    for old, new in (("levels", "heights now"), ("Tern", "Avon")):
        alike(edit(one(line, "simple", state=state), old, new), one(line.replace(old, new), "simple", state=state), share=.005)


@pytest.mark.parametrize("at,rotation", [
    ("1 0 .25 1 40 200 Tm", 0), ("1.4 0 0 .9 40 200 Tm", 0), ("0 1 -1 0 200 30 Tm", 0), ("40 200 Td", 90),
    ("0 -1 1 0 200 280 Tm", 180), (".94 .342 -.342 .94 40 60 Tm", 0), ("-1 0 0 -1 380 200 Tm", 270)])
def test_turned_and_slanted_text(at, rotation):
    line = "Quay Street Yard"
    made = edit(one(line, at=at, rotation=rotation), "Street", "Avenue")
    alike(made, one(line.replace("Street", "Avenue"), at=at, rotation=rotation), share=.005)
    assert pdf.open(stream=made)[0].rotation == rotation


def test_ligatures_follow_the_document():
    use = dict(ligatures=[("fi", "f_i"), ("fl", "f_l"), ("fi", "fi"), ("fl", "fl")])
    line, new = "The first flat of a kind", "The final flat offer if fine"
    start = one(line, letters=ALL, **use)
    assert spans(start)[0]["text"] == line
    alike(service.edit(start, 0, spans(start)[0]["id"], new, kerns=kerns), one(new, letters=ALL, **use), share=.005)


def table(prices, names, turn=False):
    sheet = Sheet()
    a, b = Font(sheet, "A", SANS, ALL), Font(sheet, "B", SERIF, ALL, "simple")
    body = "0.6 G 0.5 w "
    for k, (price, name) in enumerate(zip(prices, names)):
        y = 240 - 24 * k
        body += f"40 {y-7} m 380 {y-7} l S BT /A 11 Tf 46 {y} Td {a.tj(name)} ET "
        body += f"BT /B 12 Tf {372 - b.length(price, 12):.3f} {y} Td {b.tj(price)} ET "
        body += f"BT /A 11 Tf {240 - a.length(str(k * 7), 11) / 2:.3f} {y} Td {a.tj(str(k * 7))} ET "
    sheet.page(body, [a, b])
    return sheet.bytes()


def test_columns_keep_their_edges():
    prices, names = ["$14.50", "$9.75", "$1,204.00", "$71.00"], ["Valves", "Tar", "Paint, white", "Labour"]
    start = table(prices, names)
    for old, new in (("$9.75", "$1,119.75"), ("$1,204.00", "$4.00"), ("$71.00", "$710.00")):
        alike(edit(start, old, new), table([p.replace(old, new) for p in prices], names), share=.003)
    alike(edit(start, "Paint, white", "Paint"), table(prices, ["Valves", "Tar", "Paint", "Labour"]), share=.003)
    with pytest.raises(ValueError, match="overlap"):
        edit(start, "Tar", "Tar and every other thing the yard may need")


def centred(lines):
    sheet = Sheet()
    f = Font(sheet, "F", SERIF, ALL)
    sheet.page(" ".join(f"BT /F {s} Tf {210 - f.length(t, s) / 2:.3f} {y} Td {f.tj(t)} ET" for t, s, y in lines), [f])
    return sheet.bytes()


def test_centred_lines_stay_centred():
    lines = [("Harbour Concert", 30, 240), ("Friday evening", 16, 200), ("Free entry", 16, 176)]
    for k, new in ((0, "Harbour Evening Concert"), (1, "Friday"), (2, "Free entry for all")):
        want = [(new if i == k else t, s, y) for i, (t, s, y) in enumerate(lines)]
        start = centred(lines)
        alike(edit(start, lines[k][0], new), centred(want), share=.007)
    # A line on its own is centred on the page.
    alike(edit(centred(lines[:1]), "Harbour Concert", "Concert"), centred([("Concert", 30, 240)]), share=.003)


STORY = ("The harbour council voted on Tuesday to repair the old lighthouse before winter, after two years of "
         "delay. Work on the wall starts in Tokyo style shifts, and Vera Toft of the office for traffic says that "
         "the final cost will not exceed the first offer that was made in the town hall last week.").split()


def paragraph(words, how="both", kind="simple", width=300, size=12):
    """Set words like a browser does: as many as fit on each line."""
    sheet = Sheet()
    f = Font(sheet, "F", SERIF, ALL, kind)
    rows, body = [[]], ""
    for word in words:
        if rows[-1] and f.length(" ".join([*rows[-1], word]), size) > width:
            rows.append([])
        rows[-1].append(word)
    for k, row in enumerate(rows):
        line = " ".join(row)
        extra = (width - f.length(line, size)) / max(1, len(row) - 1) if how == "both" and k < len(rows) - 1 else 0
        x = {"right": 40 + width - f.length(line, size)}.get(how, 40)
        if kind == "simple":
            body += f"BT {extra:.4f} Tw /F {size} Tf {x:.3f} {250 - 16 * k} Td {f.tj(line)} ET "
        else:
            body += f"BT /F {size} Tf {x:.3f} {250 - 16 * k} Td {f.tj(line, extra / size * 1000)} ET "
    sheet.page(body, [f])
    return sheet.bytes()


@pytest.mark.parametrize("how,kind", [("both", "simple"), ("both", "wide"), ("left", "wide"), ("right", "simple")])
@pytest.mark.parametrize("old,new", [("Tuesday", "Monday"), ("wall", "tall wall"), ("Vera", "Dame Vera Anne"), ("first", "last")])
def test_paragraphs(how, kind, old, new):
    """Edges stay, and words that no longer fit move on to the next lines."""
    want = " ".join(STORY).replace(old, new, 1).split()
    done = edit(paragraph(STORY, how, kind), old, new)
    assert text(done) == " ".join(want)
    if how == "right":                         # Keeps its line breaks where there is room
        return
    alike(done, paragraph(want, how, kind), share=.01 if how == "left" else .05)


def test_a_full_paragraph_says_so():
    start = paragraph(STORY[:18], "both")
    with pytest.raises(ValueError, match="shorter|page"):
        edit(start, "Tuesday", "Tuesday afternoon, and again on Wednesday evening and on Thursday morning")


def marked(words, letters=ALL):
    """An underlined word, a struck one and a marked one inside a line with a bold word."""
    sheet = Sheet()
    f, b = Font(sheet, "F", SERIF, letters), Font(sheet, "B", BOLD, letters)
    x, marks, body = 40, "", ""
    for word, how in words:
        g = b if how == "bold" else f
        wide = g.length(word, 14)
        if how == "under":
            marks += f"0.8 w {x:.3f} 198 m {x + wide:.3f} 198 l S "
        elif how == "strike":
            marks += f"{x:.3f} 203.4 {wide:.3f} 0.7 re f "
        elif how == "mark":
            marks += f"q 1 0.9 0.2 rg {x - 2:.3f} 196 {wide + 4:.3f} 15 re f Q "
        body += f"BT /{g.name} 14 Tf {x:.3f} 200 Td {g.tj(word)} ET "
        x += wide + f.length(" ", 14)
    sheet.page(marks + body, [f, b])
    return sheet.bytes()


@pytest.mark.parametrize("k,new", [(0, "Send"), (1, "all signed papers"), (2, "to"), (3, "Friday noon"), (4, "ten"), (5, "a new day")])
def test_marks_and_styles_follow(k, new):
    words = [("Return", ""), ("the form", "under"), ("before", ""), ("Tuesday", "bold"), ("twelve", "strike"), ("the end", "mark")]
    want = [(new if i == k else t, h) for i, (t, h) in enumerate(words)]
    span = next(s for s in spans(marked(words)) if words[k][0] in s["text"])
    alike(service.edit(marked(words), 0, span["id"], span["text"].replace(words[k][0], new), kerns=kerns),
          marked(want), share=.005)


def test_links_and_notes_follow():
    data = one("Read our terms of service today")
    doc = pdf.open(stream=data)
    page = doc[0]
    box = page.search_for("terms of service")[0]
    page.insert_link(dict(kind=pdf.LINK_URI, uri="https://example.com", **{"from": box}))
    page.add_highlight_annot(box)
    done = edit(doc.tobytes(), "terms of service", "terms")
    made = pdf.open(stream=done)
    page, first = made[0], doc[0]
    now = page.search_for("terms")[0]
    assert page.get_links()[0]["uri"] == "https://example.com"
    for found, was in ((page.get_links()[0]["from"], first.get_links()[0]["from"]),
                       (next(page.annots()).rect, next(first.annots()).rect)):
        assert found.x0 - now.x0 == pytest.approx(was.x0 - box.x0, abs=.6)
        assert found.x1 - now.x1 == pytest.approx(was.x1 - box.x1, abs=.6)
    done = edit(doc.tobytes(), "Read our", "Read all of our")
    page = pdf.open(stream=done)[0]
    assert abs(page.get_links()[0]["from"].x0 - page.search_for("terms of")[0].x0) < .5


def test_dotted_leaders():
    def contents(rows):
        sheet, body = Sheet(), ""
        f = Font(sheet, "F", SERIF, ALL)
        dot = f.length(".", 12) + 3
        for k, (name, page) in enumerate(rows):
            x, end = 40 + f.length(name, 12) + 4, 380 - f.length(page, 12)
            body += f"BT /F 12 Tf 40 {240 - 20*k} Td {f.tj(name)} ET BT /F 12 Tf {end:.3f} {240 - 20*k} Td {f.tj(page)} ET "
            for j in range(100):
                if 372 - dot * (j + 1) > x:
                    body += f"BT /F 12 Tf {360 - dot * j:.3f} {240 - 20*k} Td {f.tj('.')} ET "
        sheet.page(body, [f])
        return sheet.bytes()
    rows = [("Introduction", "4"), ("Tides", "17"), ("Appendix", "121")]
    start = contents(rows)
    for old, new in (("Introduction", "Preface"), ("Tides", "Tides and other movements of water")):
        done = edit(start, old, new)
        alike(done, contents([(n.replace(old, new), p) for n, p in rows]), share=.1)
        assert [s["box"][2] for s in spans(done) if s["text"] == "17"] == \
            pytest.approx([s["box"][2] for s in spans(start) if s["text"] == "17"], abs=.01)


def test_text_printed_twice_changes_twice():
    def heavy(line):
        sheet = Sheet()
        f = Font(sheet, "F", SERIF, ALL)
        sheet.page("".join(f"BT {c} rg /F 24 Tf {x} {y} Td {f.tj(line)} ET " for c, x, y in (("0.7 0.7 0.7", 41, 199), ("0 0 0", 40, 200))), [f])
        return sheet.bytes()
    alike(edit(heavy("Old Harbour"), "Old", "Another"), heavy("Another Harbour"), share=.003)


# Forms ----------------------------------------------------------------------------------------------

def forms(first, second=None, deep=False, box="0 0 220 40"):
    sheet = Sheet()
    f = Font(sheet, "F", SERIF, ALL)
    body = lambda t: f"BT /F 18 Tf 10 12 Td {f.tj(t)} ET"
    a = sheet.form(body(first), [f], box)
    b = a if second is None else sheet.form(body(second), [f], box)
    if deep:
        a = b = sheet.form("q 1.2 0 0 1.2 5 5 cm /X Do Q", [], "0 0 300 80", f"/XObject<</X {a} 0 R>>")
    draw = "q 1 0 0 1 30 200 cm /A Do Q q 1 0 0 1 30 100 cm /B Do Q"
    for _ in range(2):
        sheet.page(draw, [f], f"/XObject<</A {a} 0 R/B {b} 0 R>>")
    return sheet.bytes()


def test_text_inside_forms():
    start = forms("Water table")
    assert [s["text"] for s in spans(start)] == ["Water table"] * 2
    # Used four times: only the one that was selected changes.
    done = edit(start, "table", "Avenue")
    alike(done, forms("Water Avenue", "Water table"), share=.003)
    assert text(done) == "Water Avenue Water table" and text(done, 1) == "Water table Water table"
    alike(done, start, 1, share=0)
    # A form that was made to fit its words grows with them.
    assert "Water table and more" in text(edit(forms("Water table", "Water", box="0 0 95 40"), "table", "table and more"))
    deep = edit(forms("Water table", deep=True), "Water", "Tide")
    assert text(deep) == "Tide table Water table" and text(deep, 1) == "Water table Water table"
    again = edit(done, "Avenue", "Quay")
    assert text(again) == "Water Quay Water table"


def test_shared_and_inherited_resources():
    doc = pdf.open(stream=forms("Water table"))
    table = doc.xref_get_key(doc[0].xref, "Resources")[1]
    parent = int(doc.xref_get_key(doc[0].xref, "Parent")[1].split()[0])
    doc.xref_set_key(parent, "Resources", table)
    for page in doc:
        doc.xref_set_key(page.xref, "Resources", "null")
    data = doc.tobytes()
    done = edit(data, "table", "Avenue")
    assert text(done) == "Water Avenue Water table"
    alike(done, data, 1, share=0)


# Letters the font lacks -----------------------------------------------------------------------------

def two_pages(line, other, letters=None):
    sheet = Sheet()
    a, b = Font(sheet, "F", SERIF, letters or line), Font(sheet, "F", SERIF, other)
    for f, t in ((a, line), (b, other)):
        sheet.page(f"BT /F 20 Tf 40 200 Td {f.tj(t)} ET", [f])
    return sheet.bytes()


def test_letters_come_from_another_subset_of_the_same_font():
    line, other = "Seven boats", "Quick Wizards jump"
    done = edit(two_pages(line, other), "Seven", "Quiz")
    alike(done, two_pages("Quiz boats", other, ALL), share=.005)
    again = edit(done, "boats", "jumps")       # The line now holds two fonts and still is one text
    assert "Quiz jumps" in text(again)


def test_only_missing_letters_stand_in():
    from ocr import standin
    line = "Water levels stay normal until Sunday"
    start = one(line, letters=line, size=16)
    target = spans(start)[0]["id"]
    with pytest.raises(standin.NeedsFont) as asked:
        Document.set_exact(start, 0, target, line.replace("normal", "high"))
    assert asked.value.extra["letters"] == ["g", "h"] and asked.value.extra["font"]["same"]
    done, font = Document.set_exact(start, 0, target, line.replace("normal", "high"), True)
    assert font.family == "Crimson Text"
    alike(done, one(line.replace("normal", "high"), size=16), share=.025)
    used = [s["font"] for s in pdf.open(stream=done)[0].get_texttrace() for _ in s["chars"]]
    assert len(set(used)) <= 2 and spans(done)[0]["text"] == line.replace("normal", "high")


def test_a_lookalike_is_fitted_to_its_neighbours():
    """The typeface is unknown by name, so the closest one is taken and matched in size and weight."""
    line = "Water levels stay normal"
    doc = pdf.open(stream=one(line, letters=line, size=24, path="sourceserif4/" + _file("sourceserif4")))
    for ref in range(1, doc.xref_length()):
        for key in ("BaseFont", "FontName"):
            if doc.xref_get_key(ref, key)[0] == "name":
                doc.xref_set_key(ref, key, "/ABCDEF+Zyxwv-Book")
    data = doc.tobytes()
    done, font = Document.set_exact(data, 0, spans(data)[0]["id"], line.replace("normal", "high"), True)
    glyphs = [(chr(c[0]), s["font"]) for s in pdf.open(stream=done)[0].get_texttrace() for c in s["chars"]]
    assert {c for c, f in glyphs if "Zyxwv" not in f} == {"g", "h", "i"} - set(line)
    alike(done, one(line.replace("normal", "high"), size=24, path="sourceserif4/" + _file("sourceserif4")), share=.12)


def _file(folder):
    return next(p.name for p in sorted((BUNDLED / folder).glob("*.ttf")) if "Italic" not in p.name)


def test_refusals():
    doc = pdf.open(stream=one("Signed text"))
    page = doc[0]
    widget = pdf.Widget()
    widget.field_type, widget.field_name, widget.rect = pdf.PDF_WIDGET_TYPE_SIGNATURE, "s", pdf.Rect(10, 10, 60, 30)
    page.add_widget(widget)
    data = doc.tobytes()
    with pytest.raises(ValueError, match="Signature"):
        spans(data)
    locked = pdf.open(stream=one("Locked text")).tobytes(encryption=pdf.PDF_ENCRYPT_AES_256, user_pw="a", owner_pw="b")
    with pytest.raises(ValueError, match="Encrypted"):
        spans(locked)


# Scans with hidden text ------------------------------------------------------------------------------

def test_hidden_text_follows_an_edited_scan(store, truth_ocr):
    """Recognition programs put invisible words over a scan. Search must find the new ones."""
    from ocr import samples
    from ocr.documents import png
    sample = samples.make("poster")
    sheet = Sheet(1200 * .24, 1600 * .24)
    page = sheet.doc.new_page(width=1200 * .24, height=1600 * .24)
    page.insert_image(page.rect, stream=png(sample.image))
    for item in sample.truth:
        q = item.quad * .24
        size = (q[3][1] - q[0][1]) * .8
        at = pdf.Point(q[3][0], q[3][1] - size * .2)
        wide = (q[2][0] - q[3][0]) / pdf.get_text_length(item.text, fontsize=size)
        page.insert_text(at, item.text, fontsize=size, render_mode=3, morph=(at, pdf.Matrix(wide, 1)))
    before = page.get_text().split("\n")
    doc = store.create(sheet.bytes(), "scan.pdf")
    assert doc.page(0)["mode"] == "image"
    regions = doc.regions(0)
    line = next(r for r in regions if r["level"] == "line" and r["text"].startswith("Friday"))
    word = next(r for r in regions if r["id"] == line["children"][-1])
    doc.edit(0, word["id"], "August")
    for label in (False, True):
        made = export(doc, "pdf", 0, 95, label)[0]
        after = pdf.open(stream=made)[0].get_text()
        assert line["text"] not in after and " ".join(after.split()).count("August") == 1
        assert " ".join([*line["text"].split()[:-1], "August"]) in " ".join(after.split())
        assert [t for t in before if t and t != line["text"]] == [t for t in after.split("\n") if t in before and t]
        assert "August" in pypdfium2.PdfDocument(made)[0].get_textpage().get_text_range()


def test_letters_that_are_drawings(store):
    """Type 3 fonts, as Chrome and TeX write them, are real text too."""
    def drawn(line):
        sheet = Sheet()
        shapes = {c: sheet.object("<<>>", f"600 0 0 0 500 700 d1 50 0 {100 + 60 * k} {700 - 50 * k} re f".encode())
                  for k, c in enumerate("abcdef")}
        font = lambda: None
        font.name = "T"
        font.ref = sheet.object("<</Type/Font/Subtype/Type3/FontBBox[0 0 600 700]/FontMatrix[.001 0 0 .001 0 0]/FirstChar 97"
                                "/LastChar 102/Widths[600 600 600 600 600 600]/Resources<<>>/Encoding<</Type/Encoding"
                                "/Differences[97/a/b/c/d/e/f]>>/CharProcs<<" +
                                "".join(f"/{c} {r} 0 R" for c, r in shapes.items()) + ">>>>")
        sheet.page(f"BT /T 20 Tf 40 200 Td ({line}) Tj ET", [font])
        return sheet.bytes()
    start = drawn("abcdef")
    assert store.create(start, "drawn.pdf").page(0)["mode"] == "exact"
    alike(service.edit(start, 0, spans(start)[0]["id"], "fadedface", kerns=kerns), drawn("fadedface"), share=0)


@pytest.mark.parametrize("kind", ["plain", "subset"])
def test_colours_that_are_no_round_numbers(kind):
    """26/255 is written back with fewer digits. Untouched lines still count as untouched."""
    def made(words):
        doc = pdf.open()
        page = doc.new_page(width=480, height=360)
        page.draw_rect(page.rect, color=None, fill=(247 / 255, 243 / 255, 1))
        page.insert_font(fontname="F0", fontfile=str(BUNDLED / SERIF))
        for k, line in enumerate(("Dear friends,", words, "and members may bring a guest.", "With kind regards")):
            page.insert_text((50, 80 + 30.3 * k), line, fontname="F0", fontsize=17, color=(26 / 255, 31 / 255, 67 / 255))
        if kind == "subset":
            doc.subset_fonts()
        return doc.tobytes(garbage=3, deflate=True)
    line = "the club will meet again in April"
    start = made(line)
    span = next(s for s in spans(start) if s["text"] == line)
    for word in ("March", "September", "May"):
        new = line.replace("April", word)
        alike(Document.set_exact(start, 0, span["id"], new, True)[0], made(new), share=.005)


def test_characters_beyond_ffff_in_a_character_map():
    class Stream:
        get_data = staticmethod(lambda: b"1 beginbfrange <0001> <0002> <1d538> endbfrange 1 beginbfchar <0005> <0041> endbfchar")
    from engine import cmap
    assert cmap(Stream)[0] == {b"\0\1": "\U0001d538", b"\0\2": "\U0001d539", b"\0\5": "A"}
