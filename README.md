# GlyphEdit

A local PDF editor for small, single-line corrections. Click a text region, type a replacement in the inspector, then **Apply & verify**. The editor reuses the existing PDF font resource and writes a new PDF. The original stays on disk.

## Run on macOS or Linux

Use Python 3.11 or newer (3.12 recommended) and Git. `run.sh` finds a suitable Python, including Homebrew installs that are not on your `PATH`.

```sh
git clone https://github.com/jaiparmani/glyphedit.git
cd glyphedit
sh run.sh
```

Open [localhost:8765](http://127.0.0.1:8765) and choose **Try a sample**. Change “Hello, Mumbai!” to “Hello, Pune!” and check the preview. Try undo and redo, then **Export PDF**. Stop the server with Ctrl+C. First launch installs dependencies in a virtual environment.

## How it works

- The browser holds the current PDF and ten previous revisions in memory. Refreshing clears the session. Export saves applied changes only.
- A loopback FastAPI service receives the PDF on each operation. No document database, external fonts, analytics or cloud processing of documents. Keep the server local and use trusted files.
- PyMuPDF renders a preview and reports painted glyphs. pypdf parses drawing instructions. The engine aligns character codes with glyphs in drawing order, rewrites a single text operation and creates a separate content stream for that page. Unchanged characters keep their spacing, and later text on the same line stays in place.
- Reopening the result checks Unicode, baseline, font, size, color and neighboring glyph positions. An image comparison at up to 144 dpi rejects visible differences outside a padded edit region. This cannot catch every collision with graphics inside that region. Inspect the preview before using the export.

## Text inside images

**Make editable copy** reads an image and rebuilds the page as a clean document with real text in one font, which you can then edit like any other text. Pictures, table lines, stamps, signatures and handwriting are left out, and the copy says that it is not the original document.

To replace a single word in the image itself, use the approximate edit instead. Open a scanned PDF, JPG or PNG and choose **Find text in image**, then click a word to replace it. Recognition uses [Tesseract.js](https://github.com/naptha/tesseract.js) in the browser, for printed English. Its program and language data come from the jsDelivr CDN; the page image stays on your computer. The edit covers the word with the background color and draws the new text in a standard sans, serif or mono font, so it is an approximate match. Images open as a single-page PDF, and exports are always PDF. Each edited page gets a small printed note saying its image text was replaced.

## Static build for GitHub Pages

After starting the app once, run `sh build_site.sh` to create `_site/`, which any static host can serve. It runs the same `engine.py` in a browser worker through [Pyodide](https://pyodide.org), so PDFs stay on the visitor's computer. The first visit downloads the Python runtime and PDF libraries from the jsDelivr CDN. Pyodide 0.29.0 supplies PyMuPDF 1.26.3 and Pillow 11.3.0, slightly older than the versions in `requirements.txt`.

## Current limits

20 MB per PDF, page dimensions up to 14,400 points. Pages over 2,200 points are previewed and compared at reduced resolution. Supports horizontal and vertical text, custom letter spacing, rotated pages and a subset of Identity-H fonts. Standard WinAnsi Latin fonts allow printable ASCII. For other fonts, try characters already visible in that font on the page. Fonts without an embedded program can render differently across viewers.

Nested forms, unusual encodings and complex scripts may be view-only or have limited editable regions. No automatic font substitution, paragraph reflow or font uploads yet. A line may consist of several selectable regions. Avoid digitally signed PDFs because rewriting invalidates signatures. This tool is unsuitable for secure redaction. Only edit files and fonts you have permission to use.

## Tests

After starting the app once, run from the project directory:

```sh
.venv/bin/python -m pip install httpx==0.28.1
.venv/bin/python -m unittest -v
node --check web/editor.js
```

The test suite generates fixtures in memory. It covers embedded font bytes, searchable text, shared page content, missing characters, collisions, shifted text, blank pages and API calls.

## Next milestones

1. Build a compatibility corpus with Word, Chrome, LibreOffice and design-tool exports. Track supported text coverage and rejected edits by reason.
2. Support verified additional character mappings.
3. Add before/after comparison and more recognition languages.

Review PyMuPDF licensing before distribution. No license for this repository has been selected.
