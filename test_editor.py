import base64
import json
import unittest
from io import BytesIO

import pymupdf as pdf
from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfReader

from app import app, sample
from engine import change, index, open_pdf
from engine import COPY_LABEL, LABEL
from service import convert, edit_image, view


def regions(data, n=0):
    doc, page = open_pdf(data, n)
    return index(data, page)[1]


class EditorTests(unittest.TestCase):
    def test_roundtrip(self):
        data = sample().body
        old = regions(data)
        edited = change(data, 0, old[1]["id"], "Welcome to Goa!")
        updated = regions(edited)
        self.assertEqual(updated[1]["font"], old[1]["font"])
        self.assertEqual(updated[1]["size"], old[1]["size"])
        text = PdfReader(BytesIO(edited)).pages[0].extract_text()
        self.assertIn("Welcome to Goa!", text)
        self.assertNotIn("Hello, Mumbai!", text)
        self.assertIn(b"Hello, Mumbai!", PdfReader(BytesIO(data)).pages[0].extract_text().encode())
        again = change(edited, 0, updated[2]["id"], "Evening")
        self.assertEqual(regions(again)[1]["text"], "Welcome to Goa!")

    def test_embedded(self):
        doc = pdf.open()
        page = doc.new_page()
        page.insert_font(fontname="Embedded", fontbuffer=pdf.Font("helv").buffer)
        page.insert_text((80, 70), "ABBA", fontname="Embedded")
        data = doc.tobytes()
        target = regions(data)[0]["id"]
        edited = change(data, 0, target, "BAAB")
        updated, page = open_pdf(edited, 0)
        self.assertEqual(page.get_text().strip(), "BAAB")
        self.assertEqual(doc.extract_font(doc[0].get_fonts()[0][0])[3],
                         updated.extract_font(page.get_fonts()[0][0])[3])
        # The whole font is embedded, so its other letters can be used too.
        self.assertEqual(regions(change(data, 0, target, "CAB"))[0]["text"], "CAB")
        doc.subset_fonts()
        cut = doc.tobytes()
        with self.assertRaisesRegex(ValueError, "verified font codes"):
            change(cut, 0, regions(cut)[0]["id"], "CAB")

    def test_shared_stream(self):
        doc = pdf.open()
        doc.new_page().insert_text((30, 50), "First")
        doc.new_page()
        doc[1].insert_font(fontname="helv")
        doc[1].set_contents(doc[0].get_contents()[0])
        data = doc.tobytes()
        edited = change(data, 1, regions(data, 1)[0]["id"], "Other")
        self.assertEqual(regions(edited)[0]["text"], "First")
        self.assertEqual(regions(edited, 1)[0]["text"], "Other")

    def test_overflow_and_overlap(self):
        doc = pdf.open()
        p = doc.new_page()
        p.insert_text((20, 80), "One")
        p.insert_text((60, 80), "Two")
        data = doc.tobytes()
        target = regions(data)[0]["id"]
        for value, reason in [("W"*100, "leave the page"), ("W"*6, "overlap"),
                              ("a\nb", "printable"), ("ह", "verified font codes")]:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, reason):
                change(data, 0, target, value)

    def test_shifted_neighbor(self):
        # Instructions that continue each other are one text, however the file cuts them.
        data = self.write(b"BT /helv 12 Tf 40 700 Td (One) Tj (Two ) Tj 1 0 0 rg (Three) Tj "
                          b"0 g 200 0 Td (Apart) Tj ET")
        old = regions(data)
        self.assertEqual([s["text"] for s in old], ["OneTwo", "Three", "Apart"])
        for value in ("Ox", "Longer words"):
            new = regions(change(data, 0, old[0]["id"], value))
            self.assertEqual([s["text"] for s in new], [value, "Three", "Apart"])
            # The next words of the line follow, a separate column stays.
            self.assertAlmostEqual(new[1]["box"][0] - new[0]["box"][2],
                                   old[1]["box"][0] - old[0]["box"][2], places=1)
            self.assertAlmostEqual(new[2]["box"][0], old[2]["box"][0], places=2)
        with self.assertRaisesRegex(ValueError, "overlap"):
            change(data, 0, old[0]["id"], "Far too long for the space that is there")

    def write(self, content, rotation=0):
        doc = pdf.open()
        page = doc.new_page()
        page.insert_text((40, 80), "x")
        doc.update_stream(page.get_contents()[0], content)
        page.set_rotation(rotation)
        return doc.tobytes()

    def test_custom_spacing(self):
        data = self.write(b"BT /helv 12 Tf 40 700 Td [(In) 40 (voice) -300 (AV) 80 (AIL)] TJ "
                          b"0 -20 Td (Next line) Tj ET")
        self.assertEqual(regions(data)[0]["text"], "Invoice AVAIL")
        edited = change(data, 0, regions(data)[0]["id"], "Invoice AVID now")
        self.assertEqual([s["text"] for s in regions(edited)], ["Invoice AVID now", "Next line"])
        kept = PdfReader(BytesIO(edited)).pages[0].get_contents().get_data()
        self.assertIn(b"40", kept)
        doc, page = open_pdf(data, 0)
        before = index(data, page)[3]
        doc, page = open_pdf(edited, 0)
        self.assertEqual([c[2] for c in before[:9]], [c[2] for c in index(edited, page)[3][:9]])

    def test_line_operators(self):
        data = self.write(b"BT /helv 12 Tf 14 TL 40 700 Td (One) Tj (Two) ' 1 0 (Three) \" ET")
        for number, value in [(1, "Duo"), (2, "Trio")]:
            edited = change(data, 0, regions(data)[number]["id"], value)
            self.assertEqual(regions(edited)[number]["text"], value)

    def test_rotation(self):
        for rotation in (90, 180, 270):
            for content in (b"BT /helv 12 Tf 100 400 Td (Sideways) Tj ET",
                            b"BT /helv 12 Tf 0 1 -1 0 300 400 Tm (Sideways) Tj ET"):
                with self.subTest(rotation=rotation, content=content):
                    data = self.write(content, rotation)
                    info = view(data, 0)
                    span = info["spans"][0]
                    shown = Image.open(BytesIO(base64.b64decode(info["image"]))).convert("L")
                    ink = [v / 2 for v in shown.point(lambda p: 255 * (p < 128)).getbbox()]
                    self.assertTrue((pdf.Rect(span["box"]) + (-1, -1, 1, 1)).contains(ink))
                    edited = change(data, 0, span["id"], "Upright")
                    self.assertEqual(view(edited, 0)["spans"][0]["text"], "Upright")
                    self.assertEqual(open_pdf(edited, 0)[1].rotation, rotation)

    def test_large_page(self):
        for width, height in [(2144, 3063), (14400, 9000)]:
            with self.subTest(width=width):
                doc = pdf.open()
                page = doc.new_page(width=width, height=height)
                page.insert_text((200, 300), "Large page", fontsize=40)
                page.insert_text((200, 600), "Neighbor", fontsize=40)
                data = doc.tobytes()
                info = view(data, 0)
                self.assertEqual((info["width"], info["height"]), (width, height))
                size = Image.open(BytesIO(base64.b64decode(info["image"]))).size
                self.assertLessEqual(max(size), 4401)
                edited = change(data, 0, info["spans"][0]["id"], "Changed")
                self.assertEqual([s["text"] for s in regions(edited)], ["Changed", "Neighbor"])
        doc = pdf.open()
        doc.new_page(width=14401, height=500)
        with self.assertRaisesRegex(ValueError, "preview limit"):
            view(doc.tobytes(), 0)

    def test_image_text(self):
        source = pdf.open()
        page = source.new_page(width=600, height=800)
        page.draw_rect(page.rect, color=None, fill=(.96, .95, .9))
        page.insert_text((60, 100), "Meeting", fontsize=24, color=(.1, .1, .4))
        page.insert_text((300, 100), "Tuesday", fontsize=24)
        picture = page.get_pixmap(dpi=150).tobytes("jpeg")
        doc = pdf.open()
        doc.new_page(width=600, height=800).insert_image((0, 0, 600, 800), stream=picture)
        data = doc.tobytes()
        self.assertTrue(view(data, 0)["images"])
        box = list(pdf.Rect(61, 82, 147, 105))

        def request(**new):
            return json.dumps(dict(dict(box=box, text="Meeting", value="Lunch", font="sans"), **new))
        edited = edit_image(data, 0, request())
        self.assertIn(LABEL, open_pdf(edited, 0)[1].get_text())
        self.assertEqual([s["text"] for s in regions(edited)], ["Lunch"])
        twice = edit_image(edited, 0, request(box=[300, 82, 392, 105], text="Tuesday", value="Friday"))
        self.assertEqual(open_pdf(twice, 0)[1].get_text().count(LABEL), 1)
        for bad, reason in [(dict(value="W" * 14), "overlap"), (dict(value="W" * 60), "leave the page"),
                            (dict(value="ह"), "Latin"), (dict(box=[10, 300, 90, 320]), "background")]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, reason):
                edit_image(data, 0, request(**bad))

    def test_editable_copy(self):
        picture = BytesIO()
        Image.new("RGB", (600, 800), "beige").save(picture, "PNG")
        data = convert(picture.getvalue())
        words = [dict(text=t, box=b, line=n) for t, b, n in [
            ("Garden", [50, 50, 130, 72], 0), ("Notice", [136, 51, 210, 73], 0),
            ("Meeting:", [50, 100, 110, 115], 1), ("Tuesday", [114, 101, 170, 116], 1),
            ("Noon", [400, 103, 440, 115], 1), ("Bring", [50, 140, 85, 155], 2)]]
        made = edit_image(data, 0, json.dumps(dict(words=words)))
        found = regions(made)
        self.assertEqual([s["text"] for s in found],
                         ["Garden Notice", "Meeting: Tuesday", "Noon", "Bring"])
        self.assertEqual(found[1]["size"], found[2]["size"])
        self.assertIn(COPY_LABEL, open_pdf(made, 0)[1].get_text())
        self.assertFalse(view(made, 0)["images"])
        edited = change(made, 0, found[1]["id"], "Meeting: Friday")
        self.assertEqual(regions(edited)[1]["text"], "Meeting: Friday")
        with self.assertRaisesRegex(ValueError, "No text"):
            edit_image(data, 0, json.dumps(dict(words=[])))

    def test_open_images(self):
        def encode(image, kind, **options):
            out = BytesIO()
            image.save(out, kind, **options)
            return out.getvalue()
        photo = Image.new("RGB", (379, 520), "pink")
        turned = Image.Exif()
        turned[274] = 6
        for data, shape in [(encode(photo, "JPEG"), 379 / 520), (encode(photo, "PNG"), 379 / 520),
                            (encode(photo, "JPEG", exif=turned), 520 / 379)]:
            info = view(convert(data), 0)
            self.assertAlmostEqual(info["width"] / info["height"], shape, places=2)
            self.assertTrue(info["images"])
        clear = view(convert(encode(Image.new("RGBA", (300, 300)), "PNG")), 0)
        shown = Image.open(BytesIO(base64.b64decode(clear["image"])))
        self.assertEqual(shown.getpixel((100, 100)), (255, 255, 255))
        noise = encode(Image.effect_noise((400, 400), 90), "JPEG")
        for bad, reason in [(b"junk", "PDF, JPG or PNG"), (encode(photo, "GIF"), "PDF, JPG or PNG"),
                            (noise[:len(noise) // 2], "damaged")]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                convert(bad)
        with TestClient(app, headers={"X-GlyphEdit": "1"}) as client:
            self.assertTrue(client.post("/convert", content=noise).content.startswith(b"%PDF-"))
            self.assertEqual(client.post("/convert", content=b"junk").status_code, 422)

    def test_api(self):
        with TestClient(app) as client:
            for path in ("/", "/classic/", "/classic/style.css", "/classic/editor.js"):
                self.assertEqual(client.get(path).status_code, 200)
            data = client.get("/sample").content
            url = "/page/0"
            self.assertEqual(client.post(url, content=data).status_code, 403)
            client.headers["X-GlyphEdit"] = "1"
            self.assertEqual(client.post(url, content=b"junk").status_code, 422)
            response = client.post(url, content=data).json()
            self.assertEqual(len(response["spans"]), 8)
            target = response["spans"][1]["id"]
            headers = {"X-Replacement": base64.b64encode(b"Hello!").decode()}
            edited = client.post(f"{url}?target={target}", content=data, headers=headers)
            self.assertEqual(regions(edited.content)[1]["text"], "Hello!")
            doc = pdf.open()
            doc.new_page()
            self.assertFalse(client.post(url, content=doc.tobytes()).json()["spans"])


if __name__ == "__main__":
    unittest.main()
