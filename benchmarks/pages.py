"""Synthetic benchmark pages with exact ground truth. All wording is invented.

Every page is drawn from bundled open-source fonts by a seeded generator, so any machine makes the
same pages. The two splits never share a font family, a seed or a sentence:

    dev       used while developing
    heldout   only for reporting

`office` pages use fonts from the operating system (Times New Roman, Arial, Georgia ...) to show
what happens to ordinary office documents. They are skipped where those fonts are missing.

`hindi-dev` and `hindi-heldout` hold Hindi lines, lines that mix Hindi and English, and English
lines, under the same rule: no font family, seed or sentence is shared.
"""
import re

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = Path(__file__).resolve().parent.parent / "fonts"
SYSTEM = Path("/System/Library/Fonts/Supplemental")
S = 4                                          # Drawn large, then averaged down


@dataclass(frozen=True)
class Face:
    family: str
    path: str
    axes: tuple | None
    weight: int
    italic: bool = False


@dataclass
class Word:
    text: str
    face: Face
    size: float
    quad: np.ndarray                           # Tight ink box on the page
    baseline: np.ndarray                       # Pen origin on the page
    color: tuple


@dataclass
class Line:
    text: str
    words: list
    quad: np.ndarray


@dataclass
class Page:
    name: str
    kind: str
    quality: str
    image: np.ndarray
    lines: list = field(default_factory=list)


def _axes(path, weight):
    font = ImageFont.truetype(path, 20)
    try:
        axes = font.get_variation_axes()
    except OSError:
        return None
    values = []
    for axis in axes:
        name = axis["name"].decode() if isinstance(axis["name"], bytes) else axis["name"]
        value = axis["default"]
        if "eight" in name:
            value = min(max(weight, axis["minimum"]), axis["maximum"])
        values.append(value)
    return tuple(values)


def variable(family, folder, upright, italic=None, weights=(400, 700)):
    out = [Face(family, str(FONTS / folder / upright), _axes(str(FONTS / folder / upright), w), w)
           for w in weights]
    if italic:
        path = str(FONTS / folder / italic)
        out += [Face(family, path, _axes(path, w), w, True) for w in weights[:2]]
    return out


def static(family, folder, stem, names=("Regular", "Bold", "Italic", "BoldItalic")):
    weights = dict(Regular=400, Bold=700, Italic=400, BoldItalic=700, SemiBold=600, Medium=500)
    return [Face(family, str(FONTS / folder / f"{stem}-{n}.ttf"), None, weights[n], "Italic" in n)
            for n in names]


def families(split):
    if split == "dev":
        return [
            variable("Open Sans", "opensans", "OpenSans[wdth,wght].ttf", "OpenSans-Italic[wdth,wght].ttf"),
            variable("Montserrat", "montserrat", "Montserrat[wght].ttf", "Montserrat-Italic[wght].ttf"),
            variable("Inter", "inter", "Inter[opsz,wght].ttf", "Inter-Italic[opsz,wght].ttf"),
            static("PT Serif", "ptserif", "PT_Serif-Web"),
            variable("Lora", "lora", "Lora[wght].ttf", "Lora-Italic[wght].ttf"),
            static("Crimson Text", "crimsontext", "CrimsonText"),
            variable("Arimo", "arimo", "Arimo[wght].ttf", "Arimo-Italic[wght].ttf"),
            static("Cousine", "cousine", "Cousine"),
            variable("Roboto Slab", "robotoslab", "RobotoSlab[wght].ttf"),
        ]
    if split == "hindi-dev":
        plain = ("Regular", "Bold")
        return [
            variable("Noto Sans Devanagari", "notosansdevanagari", "NotoSansDevanagari[wdth,wght].ttf"),
            static("Martel", "martel", "Martel", plain),
            static("Hind", "hind", "Hind", plain),
            variable("Eczar", "eczar", "Eczar[wght].ttf"),
        ]
    if split == "hindi-heldout":
        plain = ("Regular", "Bold")
        return [
            static("Mukta", "mukta", "Mukta", plain),
            variable("Noto Serif Devanagari", "notoserifdevanagari", "NotoSerifDevanagari[wdth,wght].ttf"),
            static("Laila", "laila", "Laila", plain),
            static("Yantramanav", "yantramanav", "Yantramanav", plain),
            static("Poppins", "poppins", "Poppins"),
        ]
    if split == "heldout":
        return [
            variable("Roboto", "roboto", "Roboto[wdth,wght].ttf", "Roboto-Italic[wdth,wght].ttf"),
            static("Lato", "lato", "Lato"),
            variable("Work Sans", "worksans", "WorkSans[wght].ttf", "WorkSans-Italic[wght].ttf"),
            variable("Source Sans 3", "sourcesans3", "SourceSans3[wght].ttf", "SourceSans3-Italic[wght].ttf"),
            variable("Libre Franklin", "librefranklin", "LibreFranklin[wght].ttf", "LibreFranklin-Italic[wght].ttf"),
            variable("Source Serif 4", "sourceserif4", "SourceSerif4[opsz,wght].ttf", "SourceSerif4-Italic[opsz,wght].ttf"),
            variable("EB Garamond", "ebgaramond", "EBGaramond[wght].ttf", "EBGaramond-Italic[wght].ttf"),
            variable("Playfair Display", "playfairdisplay", "PlayfairDisplay[wght].ttf", "PlayfairDisplay-Italic[wght].ttf"),
            static("Zilla Slab", "zillaslab", "ZillaSlab"),
            static("Courier Prime", "courierprime", "CourierPrime"),
        ]
    out = []
    for name in ("Times New Roman", "Arial", "Georgia", "Verdana", "Courier New", "Trebuchet MS"):
        names = {"": (400, False), " Bold": (700, False), " Italic": (400, True)}
        faces = [Face(name, str(SYSTEM / f"{name}{k}.ttf"), None, w, i) for k, (w, i) in names.items()]
        if all(Path(f.path).exists() for f in faces):
            out.append(faces)
    return out


TEXT = {
    "dev": dict(
        labels=["Breakfast", "Check-in", "Room type", "Parking", "Garden view", "Late arrival",
                "Laundry", "Airport shuttle", "Pool hours", "Dinner"],
        values=["served from 7:00 to 10:30", "after 14:00 at the front desk", "two double beds, 28 m2",
                "free for all guests", "available on request", "call before 21:00",
                "ready the next morning", "every 45 minutes until 23:15", "open 6:30 to 20:00",
                "three courses with coffee"],
        prose=["The small hotel sits above the harbour and has its own garden.",
               "Guests may borrow bicycles from the shed behind the kitchen.",
               "Fresh bread arrives early each day from a bakery nearby.",
               "A quiet reading room on the second floor stays open late.",
               "Our staff can suggest walks that last one hour or a full day.",
               "Please return the keys before eleven on the final morning."],
        titles=["Harbour House", "Your stay with us", "Weekend plan", "House notes"],
        swaps=[("Breakfast", "Afternoon"), ("Parking", "Kitchen"), ("Dinner", "Supper"),
               ("Laundry", "Library")]),
    "heldout": dict(
        labels=["Workshop", "Entry fee", "Lunch", "Main stage", "Lost property", "First aid",
                "Tickets", "Quiet hour", "Craft market", "Volunteers"],
        values=["starts at 9:15 in Hall 4", "12.50 per adult, 6.00 per child", "soup, salad and fruit",
                "music from 18:30 to 22:00", "ask at the blue tent", "next to the north gate",
                "sold online until 30 June", "between 13:00 and 14:00", "over 60 local makers",
                "meet daily at 8:45"],
        prose=["The summer fair returns to the river meadow for its ninth year.",
               "Visitors can try pottery, weaving and simple wood carving.",
               "Bring a jacket because evenings near the water grow cold.",
               "Children must stay with an adult inside the boating area.",
               "Buses leave from the old station every twenty minutes.",
               "The committee thanks everyone who helped paint the signs."],
        titles=["River Fair", "What to expect", "Saturday guide", "Maker village"],
        swaps=[("Workshop", "Rehearsal"), ("Lunch", "Snack"), ("Tickets", "Badges"),
               ("Volunteers", "Musicians")]),
}
TEXT["office"] = TEXT["dev"]
TEXT["hindi-dev"] = dict(
    labels=["नाश्ता", "कमरा", "भोजन", "पार्किंग", "बगीचा", "पुस्तकालय", "Check-in", "धुलाई",
            "Wi-Fi सुविधा", "यात्रा", "Room service", "स्वागत कक्ष"],
    values=["सुबह 7:00 से 10:30 तक", "दूसरी मंज़िल पर दो बड़े पलंग", "शाम को गरम रोटी और सब्ज़ी",
            "सभी मेहमानों के लिए निःशुल्क", "फूलों के बीच बैठने की जगह", "रात ९ बजे तक खुला रहता है",
            "after 14:00 at the front desk", "अगली सुबह तक तैयार", "password रिसेप्शन पर मिलेगा",
            "हर 45 मिनट में shuttle बस", "call before 21:00", "मुख्य द्वार के पास"],
    prose=["यह छोटा होटल नदी के किनारे एक पुराने बगीचे में बना है।",
           "मेहमान रसोई के पीछे रखी साइकिलें उधार ले सकते हैं।",
           "ताज़ी रोटी हर सुबह पास की बेकरी से आती है।",
           "हमारे कर्मचारी आपको छोटी और लंबी सैर के रास्ते बता सकते हैं।",
           "कृपया अंतिम दिन ग्यारह बजे से पहले चाबी लौटा दें।",
           "Guests may borrow bicycles from the shed.",
           "अपना booking नंबर front desk पर दिखाएँ।",
           "दूसरी मंज़िल का शांत वाचनालय देर तक खुला रहता है।",
           "बच्चों के लिए खेल का मैदान पूर्व दिशा में है।",
           "Online भुगतान के लिए QR code स्कैन करें।",
           "वर्षा ऋतु में छाता साथ रखना अच्छा रहेगा।",
           "Fresh bread arrives early each day."],
    titles=["नदी किनारे का घर", "आपका स्वागत है", "Weekend योजना", "घर के नियम"],
    swaps=[("नाश्ता", "व्यंजन"), ("भोजन", "मिष्ठान्न"), ("कमरा", "विश्राम"), ("यात्रा", "प्रस्थान"),
           ("बगीचा", "उद्यान"), ("धुलाई", "सफ़ाई")])
TEXT["hindi-heldout"] = dict(
    labels=["कार्यशाला", "प्रवेश शुल्क", "मुख्य मंच", "प्राथमिक उपचार", "टिकट", "हस्तशिल्प",
            "Food stalls", "खोया-पाया", "Workshop सूची", "स्वयंसेवक", "Quiet hour", "संगीत"],
    values=["हॉल 4 में 9:15 बजे शुरू", "वयस्क 50 रुपये, बच्चे 20 रुपये", "शाम 6:30 से रात १० बजे तक",
            "उत्तरी फाटक के बगल में", "30 जून तक online बिक्री", "साठ से अधिक स्थानीय कारीगर",
            "soup, salad and fruit", "नीले तंबू में पूछताछ करें", "website पर उपलब्ध है",
            "रोज़ 8:45 बजे मिलते हैं", "between 13:00 and 14:00", "शास्त्रीय गायन और तबला"],
    prose=["ग्रीष्म मेला नौवें वर्ष फिर से घास के मैदान में लौट रहा है।",
           "आगंतुक मिट्टी के बर्तन, बुनाई और लकड़ी की नक्काशी सीख सकते हैं।",
           "शाम को पानी के पास ठंड बढ़ जाती है, इसलिए जैकेट लाएँ।",
           "छोटे बच्चों के साथ एक वयस्क का होना आवश्यक है।",
           "पुराने स्टेशन से बसें प्रत्येक बीस मिनट पर चलती हैं।",
           "समिति उन सबका धन्यवाद करती है जिन्होंने चित्र बनाए।",
           "Bring a jacket because evenings grow cold.",
           "कार्यक्रम की PDF फ़ाइल email से भेजी जाएगी।",
           "विद्यार्थी अपना पहचान-पत्र दिखाकर छूट प्राप्त करें।",
           "नक्शा mobile app में भी देखा जा सकता है।",
           "Buses leave every twenty minutes.",
           "झूलों और नौकाओं के लिए अलग पंक्ति बनाएँ।"],
    titles=["ग्राम उत्सव", "क्या देखें", "Saturday कार्यक्रम", "कारीगरों की गली"],
    swaps=[("कार्यशाला", "पूर्वाभ्यास"), ("टिकट", "बिल्ला"), ("संगीत", "नृत्य"), ("हस्तशिल्प", "चित्रकला"),
           ("स्वयंसेवक", "कलाकार")])


@lru_cache(8)
def _shaper(face):
    import uharfbuzz as hb
    font = hb.Font(hb.Face(hb.Blob.from_file_path(face.path)))
    font.scale = (1000, 1000)
    if face.axes:
        tags = [a.tag for a in font.face.axis_infos]
        font.set_variations(dict(zip(tags, face.axes)))
    return font


@lru_cache(None)
def _western_digits(face):
    """Some fonts, such as Hind, print 9 for ९. What is printed counts as the right answer."""
    if not _shaper(face).get_nominal_glyph(ord("९")):
        return False
    a, b = (cv2.resize(shaped(c, face, 200)[1], (60, 90)).astype(float) for c in "९9")
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) > .9


def as_printed(text, face):
    return text.translate(str.maketrans("०१२३४५६७८९", "0123456789")) if is_hindi(text) and \
        _western_digits(face) else text


def is_hindi(text):
    return bool(re.search("[\u0900-\u097f]", text))


def shaped(text, face, size):
    """Draw a word with HarfBuzz. Returns (advance, ink, left, top), up being positive."""
    import uharfbuzz as hb
    font, raster, pen = _shaper(face), hb.RasterDraw(), 0.0
    k = size / 1000
    for piece in re.findall("[A-Za-z]+|[^A-Za-z]+", text):
        buffer = hb.Buffer()
        buffer.add_str(piece)
        buffer.guess_segment_properties()
        hb.shape(font, buffer)
        for info, at in zip(buffer.glyph_infos, buffer.glyph_positions):
            raster.transform = (k, 0, 0, k, pen + at.x_offset * k, at.y_offset * k)
            raster.draw_glyph(font, info.codepoint)
            pen += at.x_advance * k
    image = raster.render()
    e = image.extents
    ink = np.frombuffer(image.buffer, np.uint8).reshape(e.height, e.stride)[::-1, :e.width]
    return pen, ink, e.x_origin, e.y_origin + e.height


class Sheet:
    def __init__(self, width, height, paper):
        self.w, self.h = width, height
        self.base = np.empty((height, width, 3), np.float32)
        self.base[:] = paper
        self.lines = []

    def run(self, x, y, text, face, size, color, spacing=0.0):
        """Draw words on a baseline and return (end of the pen, words)."""
        font = ImageFont.truetype(face.path, size * S, layout_engine=ImageFont.Layout.BASIC)
        if face.axes:
            font.set_variation_by_axes(list(face.axes))
        words, pen = [], x
        space = font.getlength(" ") / S + 2 * spacing
        for word in text.split(" "):
            drawn = shaped(word, face, size * S) if is_hindi(word) else None
            width = drawn[0] / S if drawn else font.getlength(word) / S + spacing * (len(word) - 1)
            left, top = int(pen - size * .5), int(y - size * 1.3)
            shape = (int(width + size * 1.2), int(size * 1.9))
            layer = Image.new("L", (shape[0] * S, shape[1] * S))
            draw = ImageDraw.Draw(layer)
            if drawn:
                _, ink, across, up = drawn
                layer.paste(Image.fromarray(ink), (round((pen - left) * S + across), round((y - top) * S - up)))
            elif spacing:
                at = (pen - left) * S
                for char in word:
                    draw.text((at, (y - top) * S), char, font=font, fill=255, anchor="ls")
                    at += font.getlength(char) + spacing * S
            else:
                draw.text(((pen - left) * S, (y - top) * S), word, font=font, fill=255, anchor="ls")
            small = layer.resize(shape, Image.BOX)
            alpha = np.asarray(small, np.float32)[..., None] / 255
            view = self.base[top:top+shape[1], left:left+shape[0]]
            alpha = alpha[:view.shape[0], :view.shape[1]]
            view[:] = view * (1 - alpha) + np.array(color, np.float32) * alpha
            box = np.array(layer.point(lambda v: 255 * (v > 100)).getbbox(), float) / S
            x0, y0, x1, y1 = box + (left, top, left, top)
            words.append(Word(word, face, size, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]),
                              np.array([pen, y], float), color))
            pen += width + space
        return pen, words

    def line(self, x, y, parts, spacing=0.0):
        """`parts` are (text, face, size, colour)."""
        words = []
        for text, face, size, color in parts:
            text = as_printed(text, face)
            x, found = self.run(x, y, text, face, size, color, spacing)
            words += found
        points = np.concatenate([w.quad for w in words])
        (x0, y0), (x1, y1) = points.min(0), points.max(0)
        self.lines.append(Line(" ".join(w.text for w in words), words,
                               np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])))

    def rule(self, x0, y0, x1, y1, color):
        self.base[int(y0):int(y1), int(x0):int(x1)] = color


KINDS = ["mixed", "prose", "table", "emphasis", "columns", "caps"]
HINDI_KINDS = ["prose", "mixed", "table", "prose", "emphasis", "columns"]     # Hindi has no capitals
QUALITIES = ["clean", "clean", "clean", "jpeg", "tilted", "small", "noisy", "quarter"]


def pick(faces, bold=False, italic=False):
    return next((f for f in faces if (f.weight >= 600) == bold and f.italic == italic), None)


def draw(kind, faces, words, rng, size, swap=None):
    """One page before scanning. `swap` replaces one word everywhere, for the ideal result."""
    change = lambda t: t.replace(*swap) if swap else t
    ink = tuple(int(v) for v in rng.integers(15, 60, 3))
    if rng.random() < .25:
        ink = (24, 44, 110)
    paper = tuple(int(v) for v in rng.integers(238, 256, 3))
    regular, bold = pick(faces), pick(faces, True)
    italic = pick(faces, italic=True) or regular
    w, h = int(size * 40), int(size * 21)
    sheet = Sheet(w, h, paper)
    x, y, lead = size * 1.6, size * 2.8, size * 1.75
    take = lambda key, n: [str(t) for t in rng.permutation(words[key])[:n]]
    pairs = list(zip([l for l in words["labels"]], words["values"]))
    chosen = [pairs[i] for i in rng.permutation(len(pairs))]
    # Every page has at least one word that the edit test can replace.
    swappable = {a for a, _ in words["swaps"]}
    chosen.sort(key=lambda p: p[0] not in swappable)
    if kind != "caps":
        sheet.line(x, y, [(take("titles", 1)[0], bold, size * 1.7, ink)])
        y += lead * 1.25
    if kind == "mixed":                        # Bold label and regular value on one line
        for label, value in chosen[:7]:
            sheet.line(x, y, [(change(label) + ":", bold, size, ink), (value, regular, size, ink)])
            y += lead
    elif kind == "prose":
        for label, value in chosen[:2]:
            sheet.line(x, y, [(f"{change(label)} {value}", regular, size, ink)])
            y += lead
        for text in take("prose", 5):
            sheet.line(x, y, [(text, regular, size, ink)])
            y += lead
    elif kind == "table":
        cells = [x, x + size * 13]
        sheet.rule(x - size * .5, y - size * 1.25, w - x, y - size * 1.25 + 2, (150, 150, 150))
        for i, (label, value) in enumerate([("विवरण", "जानकारी") if is_hindi(words["titles"][0])
                                            else ("Item", "Details"), *chosen[:7]]):
            face = bold if i == 0 else regular
            for at, text in zip(cells, (change(label), value)):
                sheet.line(at, y, [(text, face, size, ink)])
            sheet.rule(x - size * .5, y + size * .5, w - x, y + size * .5 + 1, (170, 170, 170))
            y += lead
    elif kind == "emphasis":                   # A bold or italic word inside regular text
        hindi = any(is_hindi(l) for l in words["labels"])
        for i, (label, value) in enumerate(chosen[:6]):
            face = bold if i % 2 == 0 or hindi else italic
            if hindi:
                sheet.line(x, y, [("यहाँ", regular, size, ink), (change(label), face, size, ink),
                                  ("– " + value, regular, size, ink)])
                y += lead
                continue
            sheet.line(x, y, [("The", regular, size, ink), (change(label), face, size, ink),
                              ("is " + value, regular, size, ink)])
            y += lead
    elif kind == "columns":
        for k, at in enumerate((x, x + size * 19.5)):
            top = y
            for label, value in chosen[k*5:k*5+5]:
                sheet.line(at, top, [(change(label), bold, size * .95, ink)])
                top += lead * .85
                sheet.line(at, top, [(value, regular, size * .8, ink)])
                top += lead * .85
    elif kind == "caps":                       # Letterspaced capitals over regular text
        for label, value in chosen[:4]:
            sheet.line(x, y, [(change(label).upper(), bold, size * .9, ink)], size * .12)
            y += lead * .95
            sheet.line(x, y, [(value, regular, size, ink)])
            y += lead * 1.15
    return sheet


def scan(sheet, quality, seed):
    """Turn a drawing into a scan of the given quality. Moves the truth along."""
    rng = np.random.default_rng(seed)
    image, lines = sheet.base, sheet.lines
    matrix = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    h, w = image.shape[:2]
    if quality == "tilted":
        turn = cv2.getRotationMatrix2D((w / 2, h / 2), float(rng.uniform(1.2, 3) * rng.choice([-1, 1])), 1)
        matrix[:2] = turn
        image = cv2.warpAffine(image, turn, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if quality == "quarter":
        image = np.ascontiguousarray(np.rot90(image))
        matrix = np.array([[0, 1, 0], [-1, 0, w], [0, 0, 1]], float)
    if quality == "small":                     # A low-resolution copy
        k = .55
        image = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        matrix = np.diag([image.shape[1] / w, image.shape[0] / h, 1.0])
    image = cv2.GaussianBlur(image, (0, 0), {"noisy": .8, "small": .35}.get(quality, .45))
    noise = {"noisy": 9, "clean": 1.2}.get(quality, 2.0)
    fine = cv2.GaussianBlur(rng.normal(size=image.shape[:2]).astype(np.float32), (0, 0), .6)
    image = np.clip(np.round(image + (fine / fine.std() * noise)[..., None]), 0, 255).astype(np.uint8)
    if quality in ("jpeg", "noisy"):
        _, data = cv2.imencode(".jpg", image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 62])
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)[..., ::-1].copy()
    move = lambda p: np.asarray(p, float) @ matrix[:2, :2].T + matrix[:2, 2]
    grow = float(np.sqrt(abs(np.linalg.det(matrix[:2, :2]))))
    for line in lines:
        line.quad = move(line.quad)
        for word in line.words:
            word.quad, word.baseline, word.size = move(word.quad), move(word.baseline), word.size * grow
    return image


CLEAN = ("clean", "jpeg", "tilted", "quarter")  # `small` and `noisy` are reported as degraded


def spec(split, n):
    seed = {"dev": 1000, "heldout": 900_000, "office": 50_000, "hindi-dev": 2000,
            "hindi-heldout": 1_900_000}[split] + n
    rng = np.random.default_rng(seed)
    groups = families(split)
    kinds = HINDI_KINDS if split.startswith("hindi") else KINDS
    return seed, kinds[n % len(kinds)], QUALITIES[(n // len(kinds) + n) % len(QUALITIES)], \
        groups[n % len(groups)], float(rng.choice([22, 26, 30, 36]))


def make(split, n, swap=None):
    seed, kind, quality, faces, size = spec(split, n)
    sheet = draw(kind, faces, TEXT[split], np.random.default_rng(seed + 7), size, swap)
    image = scan(sheet, quality, seed)
    return Page(f"{split}-{n:03d}", kind, quality, image, sheet.lines)


COUNTS = {"dev": 60, "heldout": 60, "office": 24, "hindi-dev": 60, "hindi-heldout": 60}
