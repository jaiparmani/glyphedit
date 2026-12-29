# GlyphEdit

Edit the words and the pictures in a PDF, newspaper clipping, magazine page, poster or photo, and keep the look of the original print. Everything runs on your computer.

**[See hard examples](https://jaiparmani.github.io/glyphedit/showcase/)** · **[Try it in the browser](https://jaiparmani.github.io/glyphedit/)** · [Accuracy](ACCURACY_REPORT.md) · [Limits](KNOWN_LIMITATIONS.md)

- **Images and scans** (PNG, JPEG, WebP, scanned PDF): text is found with PaddleOCR, the typeface is matched, and your new words are drawn into the original picture at full resolution.
- **PDFs with real text**: the exact editor rewrites the PDF text itself with its own embedded font. If that font lacks a letter, you are offered the full font first.
- **Pictures in PDFs and scans**: select, replace, extract, crop, move, resize, rotate, flip, fade, copy or delete them. Text, vector art and other pictures stay as they are.

## Run on macOS or Linux

You need Git, Python 3.11 or newer (3.12 recommended) and Node.js 20 or newer.

```sh
git clone https://github.com/jaiparmani/glyphedit.git
cd glyphedit
sh run.sh
```

Open [localhost:8765](http://127.0.0.1:8765) and choose a sample or your own file. The first start installs dependencies, builds the editor, downloads the PaddleOCR models and measures your fonts, so it takes a few minutes and needs a network. Later starts do not. Stop the server with Ctrl+C. To use another port, run `PORT=8766 sh run.sh`.

## Editing text in an image

1. Click a word, line or paragraph and type. The preview is the real result, not an approximation.
2. Check **Closest fonts**. The best five are ranked; you can pick another or search all installed and bundled fonts. Size, colour, spacing, alignment and line height are measured from the print and can be changed.
3. **Move / resize** and **Perspective** change the box. Undo and redo cover every step and survive a restart.
4. **Preview** shows the finished pages without outlines or handles, with a before/after switch and the label an export would add.
5. **Export** as PNG, JPEG or PDF at the original resolution.

Unchanged words keep their original pixels. New words are assembled from the same letters printed elsewhere on the page when they are available, which is how a custom typeface that no font library contains can still match. Other letters use the matched font.

Every export embeds a record of what changed. A small visible "edited" label is on by default and can be turned off per export. Pages that look like identity documents, bank papers or certificates can be viewed but not edited.

### Photos

`tests/test_photos.py` edits simulated camera pictures: a tilted wooden sign, a curved jar with glare, a page under a hard shadow, a noisy night shot and crumpled paper. The right typeface ranks first in all five. The test fonts are among the bundled ones, so expect a close relative instead when your typeface is not installed. Weak spots:

- Rough surfaces such as wood grain can show a slightly smoother patch where the old word was.
- Very small text, strong motion blur and handwriting are not covered by the tests. Expect poor matches.
- Lines that bend more than once, for example over deep folds, are treated as a single curve.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design, the HTTP API and how to replace the OCR, font, fill or drawing engine.

## Editing pictures

1. Choose **Edit image**. Pictures on the page get an outline: solid for pictures stored in the PDF, dashed for ones found on a scan. Click one; click again to reach a picture underneath.
2. Drag to move, use the eight handles to resize and the round knob to rotate. Edges snap to the page and to other pictures (hold Alt to ignore). The side panel takes exact numbers in mm, pt or inches.
3. **Replace** takes PNG, JPEG, WebP or HEIC. You can also paste a picture or drop one on the page. The new picture keeps the old position, size and rotation, and nothing is saved until you choose how it fits and press **Replace**. If the document uses the picture several times, change this one or all of them.
4. The **Images** tab lists every picture in the document, with filters, single extraction and a ZIP of all of them. Scanned pages are searched when you open them, or all at once with **Search them**.
5. On scans and photos, a new picture is printed like the page around it: same light, paper, inks, sharpness, print dots, grain and compression. Frames and rounded corners stay. Untick **Match the page** to use its exact pixels. Screenshots always get exact pixels.
6. On a scan, **Mark a missed image** lets you draw a box around something that was not found.

Every change is saved at once, can be undone, and can be taken back per picture with **Reset**. PDFs with a password open once you enter it; the export has no password.

In the exported PDF a JPEG is embedded without recompression, minus its location and camera data, and transparency is kept. On a scan the original scan stays untouched in the file and changes are placed over it, so **a covered or deleted part of a scan can still be recovered from the PDF. Do not use this for redaction.**

Pictures drawn inside patterns or under unusual masks are shown as locked. Vector art and notes are not editable.

## The exact PDF editor

PDFs with real text use this path automatically. The earlier interface is still at `/classic/`, and the rest of this section describes it.

- The browser holds the current PDF and ten previous revisions in memory. Refreshing clears the session. Export saves applied changes only.
- A loopback FastAPI service receives the PDF on each operation. No document database, external fonts, analytics or cloud processing of documents. Keep the server local and use trusted files.
- PyMuPDF renders a preview and reports painted glyphs. pypdf parses drawing instructions. The engine aligns character codes with glyphs in drawing order, rewrites a single text operation and creates a separate content stream for that page. Unchanged characters keep their spacing, and later text on the same line stays in place.
- Reopening the result checks Unicode, baseline, font, size, color and neighboring glyph positions. An image comparison at up to 144 dpi rejects visible differences outside a padded edit region. This cannot catch every collision with graphics inside that region. Inspect the preview before using the export.

## Text inside images in the classic editor

**Make editable copy** reads an image and rebuilds the page as a clean document with real text in one font, which you can then edit like any other text. Pictures, table lines, stamps, signatures and handwriting are left out, and the copy says that it is not the original document.

To replace a single word in the image itself, use the approximate edit instead. Open a scanned PDF, JPG or PNG and choose **Find text in image**, then click a word to replace it. Recognition uses [Tesseract.js](https://github.com/naptha/tesseract.js) in the browser, for printed English. Its program and language data come from the jsDelivr CDN; the page image stays on your computer. The edit covers the word with the background color and draws the new text in a standard sans, serif or mono font, so it is an approximate match. Images open as a single-page PDF, and exports are always PDF. Each edited page gets a small printed note saying its image text was replaced.

## The version on GitHub Pages

[jaiparmani.github.io/glyphedit](https://jaiparmani.github.io/glyphedit/) is the same editor without a server. The Python engine runs in a browser worker through [Pyodide](https://pyodide.org), and the PaddleOCR models run through [ONNX Runtime Web](https://onnxruntime.ai), on the graphics card where the browser allows it. Files are never uploaded. The classic editor is at `/classic/`.

It differs from the version you run yourself:

- **First visit.** It downloads the engine, the fonts (18 MB) and, when you first open an image, the recognition models (81 MB). The browser keeps them for later visits. Program files come from the jsDelivr CDN.
- **Fonts.** Only the 408 bundled font faces are matched, because a web page cannot read the fonts installed on your computer.
- **Storage.** Documents are kept in this browser's own storage. Clearing site data deletes them, and only one open tab can save.
- **Phones.** Photos over 12 megapixels are opened at a smaller size, and reading is slower than on a computer.
- **Recognition.** Text is located on a copy of at most 1600 pixels, so very small print on a large scan can be missed.

After starting the app once, `sh build_site.sh` creates `_site/`, which any static host can serve. Set `PYTHON` to use another interpreter. The recognition models are not in the main branch: the script takes them from the `gh-pages` branch, and `tools/convert_models.py` makes them again from the PaddleOCR originals. The first build takes about two minutes, mostly for the web fonts.

## Current limits

The main editor accepts files up to 100 MB, 80 megapixels and 200 pages, and works in 8 bits per channel. The classic editor accepts 20 MB per PDF, page dimensions up to 14,400 points. Pages over 2,200 points are previewed and compared at reduced resolution. The exact editor keeps letter, pair and word spacing, alignment (left, right, centred, justified, table columns), underlines, strike-throughs, highlights, links and dotted leaders. In a paragraph, words that no longer fit move on to the next lines, but the paragraph never gains a line. Letters missing from the font are taken from another subset of the same font in the file. Otherwise a stand-in is offered for those letters only. Fonts without an embedded program can render differently across viewers.

In scans and pictures, Hindi is read, matched and edited like English, also in mixed lines. In the text of PDFs, joining scripts (such as Arabic and Devanagari) can be shortened or rearranged only where no new letter shapes are needed. Text that would run into its neighbours, or off the page, is refused with a message that says how much to shorten it. Paragraphs do not flow across columns or pages. Signed and restricted PDFs are refused. In a scan with invisible recognised text, that text follows the edit on export. This tool is unsuitable for secure redaction. Only edit files and fonts you have permission to use.

## Tests

After starting the app once, run from the project directory:

```sh
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
(cd frontend && npm test)
```

`test_editor.py` covers the exact PDF engine. `tests/` covers measurement against known fonts, documents and export, real PaddleOCR, photos, picture editing (`test_objects.py`, checked with PDFium as a second renderer; `test_objects_blend.py` compares new pictures on scans with the same page printed again, and `benchmarks/pictures.py` makes sheets of that to look at), the static site's recognition and in-browser API (skipped without `models/`), and visual regressions: each edit is compared with the same page typeset afresh and with a reference image in `tests/golden`. After an intended visual change, review the result and run `pytest tests/test_visual.py --update-golden`.

## Licensing

Bundled fonts are under the SIL Open Font License or Apache License; each folder in `fonts/` has its licence. The PaddleOCR models on the static site are under the Apache License 2.0. Review PyMuPDF licensing before distribution. No license for this repository has been selected.
