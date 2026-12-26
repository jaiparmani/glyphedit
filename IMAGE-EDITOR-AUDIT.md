# Image editor audit

State of the repository at `eb3b16b`, before the visual image editor.

## What exists

| Part | Role | Reuse |
|---|---|---|
| `engine.py` | Rewrites one text operation in a PDF page and verifies the result | Unchanged. Image edits are applied after it |
| `ocr/documents.py` | Documents on disk, one undo history of snapshots, page compositing | Extended: snapshots gain an `objects` map |
| `ocr/api.py`, `app.py` | Local API, host and header checks, strict CSP | Extended with object and asset routes |
| `ocr/engines/*` | Replaceable OCR, font, fill and drawing engines | The registry gains a `regions` engine |
| `ocr/export.py` | PNG, JPEG, PDF with provenance | Extended |
| `frontend/` | React + Konva canvas, store with a write queue, quads and view maths | Extended with modes, an object layer and panels |
| `web/`, `scan.py`, `rebuild.py` | Classic editor | Untouched |

Coordinates: every page has a fixed pixel size. Quads are four page-pixel points in reading order. PDF points map to pixels through PyMuPDF's transformation and rotation matrices.

## Findings

1. **No image objects.** Images in a PDF could not be seen, selected or changed.
2. **Whole pages were rasterised.** A text edit on a scanned PDF page replaced that page with one picture on export, losing other native content.
3. **Repeated work.** `service.view` renders a page preview each time exact text regions are listed, though the caller only needs the text.
4. **Opening is linear in pages.** Every page is traced on open to choose its mode.
5. **Passwords.** Encrypted PDFs were refused.
6. **Undo** keeps 200 snapshots. Snapshots hold only edits, so they are small.
7. **Phones.** The side panel stacks below the canvas, but there is no two-finger zoom, and controls are smaller than a fingertip. The server listens only on this computer, so a real phone cannot reach it; a phone needs the browser build.
8. **No dark mode.** Colours are written directly in the style sheet.
9. **Sensitive documents.** The ID, bank and certificate guard depends on detected text. Image edits must run the same check, or photos on an ID could be swapped.

## Tools considered

| Tool | Decision |
|---|---|
| PyMuPDF | Used for rendering, extraction, matrices and writing objects. Already present |
| pypdf | Used to parse and rewrite drawing instructions. Already present |
| OpenCV | Used to find pictures on scans. Already present |
| PDF.js | Not used. It would duplicate rendering and can not write PDFs |
| Layout models (PP-DocLayout, DocLayout-YOLO) | Not used now. Each adds a large download. The `regions` engine is replaceable, so one can be added |
| pillow-heif | Added for HEIC photos |
| pypdfium2 | Added for tests only, as the independent second renderer |
