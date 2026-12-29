"""Choose the script of each line, and read Hindi with a recogniser made for Devanagari.

The main recogniser does not know Devanagari. It leaves such words out and is still sure of the
rest: "Weekend योजना" comes back as "Weekend" with 98%. So its confidence can not choose the
script. Every line is shown to the Devanagari recogniser too, which also knows English and finds
Devanagari only where it is printed. Everything is a generator without any model inside, so the
desktop, server and browser versions behave alike.
"""
import re
import unicodedata
from pathlib import Path

import numpy as np

from .. import geometry as geo
from ..interfaces import OcrLine
from ..shaping import DEVANAGARI, LATIN, shaped
from .lines import SURE, join

CLEAR = .9                                     # Mean certainty of a Hindi line that can be relied on
MIXED = .75                                    # Needed when most letters are not Devanagari
DOUBT = .6                                     # Below this nothing is read as Hindi at all
UNSURE = .79                                   # Shown as "Unsure" in the editor, which starts at 0.8
WEAK = .45                                     # Detection score that is enough for a Hindi line
SIDE = .35                                     # Room beside the line, or a final danda gets lost
WESTERN = str.maketrans("०१२३४५६७८९", "0123456789")
FIGURES = re.compile("[0-9\u0966-\u096f]")


def characters():
    return Path(__file__).with_name("hindi.txt").read_text("utf-8").split("\n") + [" "]


def tidy(text):
    """One way of writing each letter. The model can give the dot of ड़ twice."""
    return re.sub("\u093c+", "\u093c", unicodedata.normalize("NFC", text)).strip()


def _wide(quad):
    w, h = geo.size(quad)
    return geo.sub_quad(quad, -SIDE * h, 0, w + SIDE * h, h)


def _score(letters):
    return float(np.mean([p for _, p, _ in letters])) if letters else 0.0


def only(image, faint):
    """Those of the weakly detected lines that are Hindi. A generator like `pick`.

    The detector is less sure of large Hindi letters, because of the bar along their top. For any
    other text the usual limit stays.
    """
    found = yield from pick(image, faint)
    return [v for v in found if shaped(v.text) and v.confidence >= CLEAR]


def insert(lines, more):
    """Add lines where they belong on the page, leaving the order of the others alone."""
    for new in more:
        top = new.quad[:, 1].min()
        at = next((i for i, v in enumerate(lines) if v.quad[:, 1].min() > top), len(lines))
        lines.insert(at, new)
    return lines


def pick(image, lines):
    """Replace the lines that hold Devanagari by their Hindi reading.

    A generator: yields (recogniser, crop) with "hindi" or "rec" and receives (text, score, letters).
    `letters` lists (character, certainty, place) of the Hindi reading, places running from 0 to 1
    along the crop.
    """
    for i, line in enumerate(lines):
        best = None
        for turned in (False, True):
            quad = np.roll(line.quad, -2, 0) if turned else line.quad
            crop = geo.rectify(image, _wide(quad))
            letters = (yield "hindi", crop)[2]
            score = _score(letters)
            seen = "".join(c for c, _, _ in letters)
            mine, other = len(DEVANAGARI.findall(seen)), len(LATIN.findall(seen))
            # English that is upside down can look like it holds a Devanagari letter.
            if mine and score > max(DOUBT if mine > other else MIXED, best[0] if best else 0):
                best = score, crop, letters, quad
            # The other way round is only worth a look while neither reading is sure.
            if best and best[0] >= CLEAR or line.confidence > SURE:
                break
        if best:
            score, crop, letters, quad = best
            text = tidy((yield from _figures(crop, letters)))
            lines[i] = OcrLine(text, score if score >= CLEAR else min(score, UNSURE), quad)
    work, answer = join(image, lines, hindi=True), None
    while True:
        try:
            crop = work.send(answer)
        except StopIteration as done:
            return done.value
        text, score, _ = yield "hindi", crop
        answer = tidy(text), score


def _figures(crop, letters):
    """Read numbers and English words in a Hindi line again with the main recogniser.

    The Hindi model mixes up 45 and ४५. The second reading counts only if it is surer and not
    shorter. The main recogniser reads a printed ५ as 4, so it can never change the value of a
    number read in Devanagari digits, only show that Western ones are printed.
    """
    words, word = [], []
    for letter in [*letters, (" ", 1.0, 1.0)]:
        if letter[0] == " ":
            words.append((word, letter[2]))
            word = []
        else:
            word.append(letter)
    out, start, width = [], 0, crop.shape[1]
    for k, (word, place) in enumerate(words):
        end = width if k == len(words) - 1 else _gap(crop, place * width)
        text = "".join(c for c, _, _ in word)
        if LATIN.search(text) or FIGURES.search(text):
            if end - start > 4:
                again, score, _ = yield "rec", np.ascontiguousarray(crop[:, start:end])
                if _better(text, _score(word), again.strip(), score):
                    text = again.strip()
        out.append(text)
        start = end
    return " ".join(w for w in out if w)


def _gap(crop, x):
    """The middle of the white space nearest to a space that was read, so no letter is cut."""
    h, w = crop.shape[:2]
    a, b = int(max(0, x - .5 * h)), int(min(w, x + .5 * h))
    columns = np.ptp(crop[:, a:b].astype(np.float32).mean(2), 0)
    if not len(columns):
        return int(np.clip(x, 0, w))
    white = columns <= columns.min() + .25 * np.ptp(columns)
    edges = np.flatnonzero(np.diff(np.r_[False, white, False].astype(int)))
    gaps = [(p, q) for p, q in zip(edges[::2], edges[1::2])]
    p, q = max(gaps, key=lambda g: (g[1] - g[0]) - .3 * abs((g[0] + g[1]) / 2 + a - x))
    return a + (p + q) // 2


def _better(old, sure, new, score):
    if score <= sure or len(new) < len(old) or " " in new or not new.isascii():
        return False
    if DEVANAGARI.search(old) and not LATIN.search(old) and not re.search("[0-9]", old):
        # 0, 2 and 3 look much the same in both scripts, so they prove nothing.
        return new == old.translate(WESTERN) and bool(re.search("[14-9]", new))
    return True
