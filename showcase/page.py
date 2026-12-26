"""Write index.html from the measured results, so that the page can only show real output."""
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).parent
R = json.loads((HERE / "results.json").read_text())
SCORE = json.loads((HERE / "score.json").read_text())

# Where the divider rests: just before the changed word.
REST = dict(sign=47, jar=53, shadow=41, night=57, photocopy=27, timetable=41, crumpled=64)
CASES = [
    ("sign", "Painted on wood", "Blackletter, gold on dark grain, photographed from the side. The new word follows the "
     "slope and picks up the light. Look closely above “Library”: the grain is a little smoother where the old "
     "word was taller."),
    ("jar", "Wrapped around a jar", "The line bends with the glass and a glare runs through it. The small capitals "
     "stay small capitals."),
    ("shadow", "Under a hard shadow", "Half of the word is in the sun and half is not. The new letters change "
     "brightness where the shadow falls."),
    ("night", "On bricks, at night", "Little light, a grainy camera and mortar lines running through the letters."),
    ("photocopy", "A dirty photocopy", "Typewriter text, crooked, with specks touching the letters. A shorter word "
     "goes in and the rest of the line closes up, one typewriter step at a time."),
    ("timetable", "One time in a timetable", "Narrow figures on a tinted, noisy row. The columns stay where they are."),
    ("crumpled", "On crumpled paper", "The baseline wavers with the folds. A longer word keeps to it."),
]


def slide(name, was, now, start=50, kind="webp", first=False):
    r = R[name]
    size = f'width="{r["width"]}" height="{r["height"]}"'
    lazy = "" if first else ' loading="lazy"'
    return f'''<div class="slide" data-start="{start}">
<img src="img/{name}-before.webp" {size}{lazy} draggable="false" alt="Before: {escape(was)}">
<img class="new" src="img/{name}-after.webp" {size}{lazy} draggable="false" alt="Edited: {escape(now)}">
<i></i><b>Before</b><b>Edited</b>
<input type="range" min="0" max="100" step="2" value="{start}" aria-label="Compare before and edited">
</div>'''


def proof(name):
    r = R[name]
    size = f'width="{r["close"][0]}" height="{r["close"][1]}" loading="lazy"'
    return f'''<dl class="proof">
<div><dt>Before</dt><dd><img src="img/{name}-before-close.webp" {size} alt="{escape(r["old"])}"></dd></div>
<div><dt>Edited with GlyphEdit</dt><dd><img src="img/{name}-after-close.webp" {size} alt="{escape(r["new"])}"></dd></div>
<div><dt>Printed fresh with the new words, for comparison</dt><dd><img src="img/{name}-fresh-close.webp" {size} alt="{escape(r["new"])}"></dd></div>
</dl>'''


def case(name, title, words):
    r = R[name]
    return f'''<article class="case">
{slide(name, r["old"], r["new"], REST[name])}
<div class="words"><h3>{title}</h3><p>{words}</p>
{proof(name)}</div>
</article>'''


def score():
    rows = []
    for row in SCORE["rows"]:
        cells = "".join(f'<td>{row[part][1]}</td><td class="was">{row[part][0]}</td>' for part in ("clean", "rough"))
        rows.append(f'<tr><th scope="row">{row["name"]}</th>{cells}</tr>')
    return "\n".join(rows)


PAGE = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>GlyphEdit: change the words, keep the page</title>
<meta name="description" content="Edit the text and the pictures in scans, photos and PDFs. See hard examples before and after, next to a fresh print of the same words.">
<link rel="preload" href="type/title.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="style.css">
</head>
<body>
<header class="band hero">
<nav><strong>GlyphEdit</strong><a href="../">Open the editor</a></nav>
<div class="two">
<div class="say">
<h1>Change the words. Keep the page.</h1>
<p>GlyphEdit edits text and pictures in scans, photos and PDFs. It finds the typeface, the weight of every word, the ink and the slope of the line, then prints your words the same way.</p>
<a class="go" href="../">Open the editor</a>
<small>Free. No account. Your files stay on your device.</small>
</div>
<div>{slide("guest", R["guest"]["old"], R["guest"]["new"], 36, first=True)}</div>
</div>
</header>
<main>
<section class="band">
<div class="head"><h2>One line, three styles</h2>
<p>“Breakfast” is bold, the times are regular and “every day” is italic, on a tilted card with a coffee ring. Set all of it in one font and the change jumps out. Here only the times change.</p></div>
{proof("guest")}
</section>
<section class="band dark">
<div class="head"><h2>Text in difficult places</h2>
<p>Drag the divider on any picture. Under each one is the line up close, and the same line as it looks when the page is made again with the new words.</p></div>
<div class="cases">
{"".join(case(*c) for c in CASES[:6])}
<article class="case wide">
{slide("crumpled", R["crumpled"]["old"], R["crumpled"]["new"], REST["crumpled"])}
<div class="words"><h3>{CASES[6][1]}</h3><p>{CASES[6][2]}</p>
{proof("crumpled")}</div>
</article>
</div>
</section>
<section class="band">
<div class="head"><h2>Pictures on a crooked scan</h2>
<p>GlyphEdit finds the pictures on a scanned page, even when the page went in at an angle. Replace, move, resize or remove them.</p></div>
<div class="cases">
<article class="case">
{slide("swap", "a sunset photo on a scanned magazine page", "a morning photo in the same place")}
<div class="words"><h3>Swap a photo</h3><p>The scan is turned by {abs(R["swap"]["turn"]):.1f}°, and so is the new photo. It fills the same corners.</p></div>
</article>
<article class="case">
{slide("remove", "a drawing beside the text", "the drawing is gone and the paper is whole", 68)}
<div class="words"><h3>Take a drawing out</h3><p>The paper behind it is filled in, with its texture and shading.</p></div>
</article>
</div>
</section>
<section class="band dark">
<div class="head"><h2>In a PDF, text stays text</h2></div>
<article class="case wide">
{slide("brochure", "Eleven quiet coves, open from May until October", "Twelve quiet coves, open from May until September", 70)}
<div class="words">
<ul class="facts">
<li><b>You can still select, search and copy it.</b> The PDF’s own text is rewritten. Nothing is flattened into a picture.</li>
<li><b>Same typeface.</b> This PDF carried only the letters it used, with no “T” or “w” for “Twelve”. GlyphEdit says so and offers the full font before it changes anything.</li>
<li><b>Checked by a second program.</b> Drawn with the PDF engine used in Chrome, the edited page differs from a newly made one by {R["brochure"]["difference"]} out of 255 levels on average.</li>
</ul>
</div>
</article>
</section>
<section class="band score">
<div class="head"><h2>Measured on pages it had never seen</h2>
<p>{SCORE["about"]}</p></div>
<table>
<thead><tr><th scope="col"><span hidden>Measure</span></th><th scope="col">Clean pages</th><th scope="col">Last version</th><th scope="col">Rough scans</th><th scope="col">Last version</th></tr></thead>
<tbody>
{score()}
</tbody>
</table>
<p class="note">{SCORE["note"]}</p>
</section>
<section class="band">
<div class="head"><h2>What to know first</h2></div>
<div class="limits">
<div><h3>These pages were made for this demo</h3><p>Every document and photo here is synthetic, so that a fresh print exists to compare with. The edits are the desktop version’s own output, not retouched.</p></div>
<div><h3>Not for official papers</h3><p>Pages that look like identity documents, bank papers or certificates cannot be rewritten. You can add a visible note beside the text instead.</p></div>
<div><h3>Edits are on record</h3><p>Every export carries a list of what was changed. A small “edited” label on the page is on unless you turn it off.</p></div>
<div><h3>Where it struggles</h3><p>Handwriting, strong blur and very small text match poorly. If your typeface is not in the library, you get the closest five to choose from. Hindi in scans is not supported yet.</p></div>
</div>
</section>
</main>
<section class="band end">
<h2>Try it on your own page</h2>
<a class="go" href="../">Open the editor</a>
<footer>
<span>Works in the browser on phones and computers. The first visit downloads the recognition models.</span>
<span><a href="https://github.com/jaiparmani/glyphedit">Source code and full benchmark</a></span>
</footer>
</section>
<script type="module" src="slide.js"></script>
</body>
</html>
'''

if __name__ == "__main__":
    (HERE / "site" / "index.html").write_text(PAGE)
