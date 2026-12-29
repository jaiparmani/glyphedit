# Architecture

GlyphEdit is one local app with two editing paths that share a UI, an undo history and an exporter.

| Page type | Path | What happens |
|---|---|---|
| PDF page with real text | **exact** (`engine.py`, already in the repo) | The PDF drawing instructions are rewritten in the original font and verified. |
| Image, scan, or PDF page without readable text | **image** (`ocr/`) | OCR, font matching, inpainting, then rendering new glyphs into the pixels. |

## Modules

```
app.py                 FastAPI app: classic routes, /api router, static files
engine.py service.py   Existing exact-font PDF engine (reused unchanged)
scan.py rebuild.py     Existing helpers behind the classic UI and static build
web/                   Classic UI, served at /classic
pages/                 The static site: worker.js runs the engine in the browser, bridge.py calls the API
tools/                 build_pages.py packs the static site, convert_models.py makes its OCR models
ocr/
  interfaces.py        Protocols: OcrEngine, FontMatcher, Inpainter, TextRenderer
  registry.py          Name -> engine; selected with GLYPHEDIT_* variables
  geometry.py          Quads, homographies, vanishing-point fit
  layout.py            OCR lines -> words, lines, paragraphs
  typography.py        Ink, colour, baseline, spacing, blur and grain measurement
  catalog.py           Installed + bundled fonts, disk-cached metrics
  shaping.py           Joins Hindi letters with HarfBuzz, and measures and draws them
  engines/             paddle.py, onnx.py, hindi.py, fontmatch.py, inpaint.py, render.py
  standin.py           A full font for PDFs that lack a letter
  review.py            Corrections, batch edits, reset, notes
  journal.py           Logs without document text
  documents.py         Import, storage, snapshots, undo/redo, compositing
  export.py            PNG, JPEG, PDF and provenance metadata
  sensitive.py         Declines identity, banking and similar documents
  api.py               /api routes
objects/
  model.py             The shared object model, frames, crops and fitting rules
  native.py            Walks a page's drawing instructions; finds and rewrites pictures
  regions.py           Finds pictures on scans; makes the paper that covers a removed one
  assets.py            Replacement pictures: checks, storage, embedding
  pages.py             Lists, edits, composes and extracts the objects of a document
frontend/              React + TypeScript + Konva editor (Vite)
fonts/                 Bundled open-source fonts with their licences
benchmarks/            Synthetic pages with known answers, measurements, results
showcase/              Hard examples and the page that shows them
tests/                 Fixtures, unit, API and visual regression tests
```

## Image path

1. **Import.** The decoded original is stored once, losslessly, and never modified. A PDF page that is a single full-page image uses that image at its native resolution; other pages render at 300 dpi.
2. **Detect.** PaddleOCR returns line quads, text and confidence. Word boxes come from ink gaps in the rectified line. Lines are grouped into paragraphs by angle, size, gap and overlap.
3. **Perspective.** If the line directions on a page converge measurably better than they run parallel, each quad is rebuilt towards the shared vanishing point.
4. **Typography, on demand.** The region is rectified. Every catalogue font is ranked by the word widths it predicts, then the best are drawn and compared with the scan word by word. The top five distinct families are returned with size, baseline and spacing solved for each.
5. **Reconstruct.** Only ink pixels are masked. A smooth background is filled in and texture is copied from nearby clean pixels.
6. **Render.** Text is drawn at 4x in rectified space, blurred and grained to match the scan, then warped through the quad's homography.

### Hindi

- The main recogniser does not know Devanagari and is confidently wrong about it: it reads “Weekend योजना” as “Weekend”. So `ocr/engines/hindi.py` shows every line to a second recogniser, PP-OCRv5 for Devanagari. A line is replaced only if Devanagari letters are found with enough certainty. Below 90% it is marked “Unsure”.
- That recogniser confuses 45 and ४५ and is weaker in English, so numbers and English words in a Hindi line are read again by the main one. The second reading must be surer and not shorter, and can never change the value of a number.
- The detector is less sure of large Hindi titles. Weaker finds are kept only if they clearly read as Hindi.
- Letters are joined with HarfBuzz (`uharfbuzz`), which also runs in the browser. A letter and its signs count as one unit for spacing and word gaps. The direction of a line comes from the bar its letters hang from.
- Fonts that are only there for Hindi are not offered for English lines, so English matching is unchanged.

### Photographs

- **Light.** When the paper brightness varies, it is estimated three ways (local median, and painting over dark or light strokes, which keeps hard shadow edges) and the one that separates ink from paper best is divided out before measuring. New ink takes on the light of the paper around it only if the printed ink does.
- **Curves.** A line on a jar or a bowed page gets one `sag` value: the depth of a parabola in its rectified space. Measuring, erasing and drawing all follow it.
- **Tilt.** Words cut out of a tilted page are resampled to the line's own scale before they are reused, because the near end covers more pixels than the far end.
- **Sharpness.** Blur is measured by averaging ink coverage at each distance from the letter outline, so sensor noise and paper texture cancel out. It is capped by the stroke width.

### Looking like the same typeface

Many publications use custom typefaces that no catalogue contains. With `reuse` on:

- Words that did not change keep their original pixels. If they must move, the printed word itself is moved.
- A changed word is assembled from letters of the same style already printed on the page when all of its letters are available.
- Only the remaining words are drawn with the matched font.

Everything is recomputed from the untouched original plus the current edits, so repeated edits never degrade the image and pixels away from an edit stay identical.

## Picture path

- **Finding.** `native.py` follows the page's instructions through nested forms and records each picture's matrix, clip and graphics state. On pages that are mostly one scan, `regions.py` (engine kind `regions`, replaceable in the registry) also looks for areas that are neither paper nor recognised text. Where both find the same thing the stored picture wins.
- **Editing.** An edit is a record of `quad`, `crop`, `fit`, flips, `opacity`, `hidden` and `asset`. The page is composed from the untouched source each time. The changed picture is redrawn at its own place in the instructions, so stacking order holds. Nested forms on the way to it are written out for that page only.
- **Checking.** Before an edit is saved the page is drawn with and without it. If anything outside the old and new boxes differs, the edit is refused.
- **Scans.** The host scan is drawn as before, then a patch of matching paper, then the picture. Text edits on scans are exported the same way instead of as a whole-page picture.
- **Coordinates.** `Objects.to_page` maps PDF space to page pixels, including rotation, crop box offsets and `UserUnit`.

## State

```
Document { original pages, base.pdf revisions, history: [Snapshot], cursor }
Snapshot { label, time, revision, edits: { region_id: Edit }, objects: { "page:id": ObjectEdit } }
```

An exact edit adds a PDF revision. An image edit changes `edits`. Undo and redo only move `cursor`; both are saved to disk.

## Without a server

`build_site.sh` marks `index.html` with `<meta name="engine" content="browser">`. `frontend/src/backend.ts` then sends every API request to `pages/worker.js` instead of the network. Nothing else in the editor knows the difference.

- The worker loads Pyodide and calls the same `/api` routes through a small ASGI bridge, so both versions share one implementation.
- `ocr/engines/onnx.py` holds recognition as a generator that yields each model input and receives the output. ONNX Runtime drives it directly in Python. In the browser the worker drives it, because model calls there are asynchronous: a request that needs an unread page stops with `Unread`, the worker runs the models, and the request runs again.
- The models run in `pages/reader.js`, a second worker. WebAssembly memory never shrinks while its worker lives, so phones end this one after each page. Phones also use the processor only and never hold both large models at once.
- `bridge.configure(small)` sets the limits for phones: cache sizes, the size of the parts looked at, and the largest photo.
- PyMuPDF and the HEIC reader are loaded when a request first needs them. `bridge.missing` checks this before any change is made.
- Work that is likely to be needed next waits in `bridge.waiting` and is done by `rest()` while no request is open.
- WebAssembly threads need cross-origin isolation headers, which GitHub Pages cannot send. `pages/isolate.js`, a service worker, adds them. `frontend/src/threads.ts` registers it only on computers without a usable graphics card.
- HarfBuzz comes as a wheel for the Python inside Pyodide, next to the other packages in `engine/`.
- Documents live in IndexedDB. A Web Lock lets only one tab save.
- Fonts are measured at build time. The editor loads each face as a small web font, while the engine uses the complete files.

## Privacy and provenance

- The server listens on 127.0.0.1, checks the Host header and requires `X-GlyphEdit: 1` on writes. The editor page may load only its own files.
- Setup downloads packages and OCR models. After that nothing needs a network.
- Exports embed the source hash, engines and every before/after text change. A small visible label is on by default, as in the classic image edit, and can be turned off per export.

## HTTP API

All writes need the header `X-GlyphEdit: 1`. Errors are `{"detail": "message"}`. A `quad` is `[[x,y] x4]`, in page pixels, ordered top-left, top-right, bottom-right, bottom-left **in reading direction** (rotated text has a rotated quad).

```ts
type Quad = [number, number][]
interface FontInfo { id: string; family: string; style: string; weight: number; italic: boolean; source: 'system' | 'bundled' }
interface Style {
  font_id: string; size: number          // px in the quad's rectified space
  color: string                          // #rrggbb
  letter_spacing: number; line_height: number   // px
  baseline: number                       // px from the top of the quad to the first baseline
  align: 'left' | 'center' | 'right' | 'justify'
  stretch: number                        // horizontal scale, 1 = natural
  wrap: boolean                          // wrap at the quad width
  fit: 'none' | 'shrink'                 // shrink to stay inside the quad
  texture: boolean                       // match scan blur and grain
  reuse: boolean                         // reuse the page's own printed words and letters where possible
}
interface Region {
  id: string; level: 'word' | 'line' | 'paragraph'; text: string; quad: Quad
  angle: number; confidence: number      // 0..1
  parent: string | null; children: string[]
  align: string; mode: 'image' | 'exact'
}
interface Edit { region_id: string; page: number; original_text: string; text: string; quad: Quad; style: Style }
interface Page { index: number; width: number; height: number; mode: 'image' | 'exact'; version: string }
interface Doc {
  id: string; name: string; kind: 'image' | 'pdf'; pages: Page[]; edits: Edit[]
  history: { label: string; time: string; page: number }[]; cursor: number   // history[0] is "Opened"
  can_undo: boolean; can_redo: boolean; blocked: string | null               // reason editing is declined
}
```

| Route | Result |
|---|---|
| `GET /api/health` | `{ok, engines: {ocr, fonts, inpaint, render}, fonts: number}` |
| `GET /api/samples` | `[{id, title}]` |
| `POST /api/samples/{id}` | `Doc` |
| `GET /api/documents` | `[{id, name, updated, pages}]`, newest first |
| `POST /api/documents` (multipart `file`) | `Doc` |
| `GET /api/documents/{id}` / `DELETE` | `Doc` / `{ok}` |
| `GET /api/documents/{id}/pages/{n}/image?v={version}[&original=1]` | PNG |
| `POST /api/documents/{id}/pages/{n}/detect[?force=1]` | `{regions: Region[], doc: Doc}`; the first call can take several seconds |
| `GET /api/documents/{id}/pages/{n}/regions/{rid}/typography` | `{style: Style, matches: [{font: FontInfo, score, style: Style}], measured: {stroke, slant, blur, line_spacing}}`. `matches` has at most five, best first. Image regions only. |
| `GET /api/fonts` | `FontInfo[]` |
| `GET /api/fonts/{fid}/file` | TTF/OTF usable with `FontFace` |
| `POST /api/documents/{id}/pages/{n}/preview` `{region_id, text, quad, style}` | PNG patch to lay over the page. Header `X-Patch-Box: x,y,w,h` in page px, `X-Overflow: 0 or 1`, `X-Reused: 0..1` (share of characters drawn from original print) |
| `POST /api/documents/{id}/pages/{n}/edits` `{region_id, text, quad?, style?}` | `Doc`. Exact regions take only `text`. 409 if an overlapping region is already edited. Empty text removes the text. |
| `DELETE /api/documents/{id}/pages/{n}/edits/{rid}` | `Doc` (restores that region) |
| `POST /api/documents/{id}/undo` / `redo` | `Doc` |
| `POST /api/documents/{id}/export` `{format: 'png' or 'jpeg' or 'pdf', page, quality, label}` | File. PNG and JPEG export `page`; PDF exports every page. |
| `GET /api/documents/{id}/provenance` | JSON record |

Region ids on image pages are stable. After an exact edit, call `detect` again for that page because its ids can change.

### Pictures and drawings

`PageObject` and `ObjectChange` are in `frontend/src/types.ts`. Changes return `{ doc, id, objects }`.

| Route | Result |
|---|---|
| `GET /api/documents/{id}/pages/{n}/objects` | Pictures and drawings; `?every=true` adds text, vector art, notes and the page |
| `POST /api/documents/{id}/pages/{n}/objects` | Add: `kind` is `image`, `copy`, `drawing` or `region` (a missed picture on a scan) |
| `PUT /api/documents/{id}/pages/{n}/objects/{oid}` | Change; `scope: "all"` covers every use of the same picture |
| `DELETE /api/documents/{id}/pages/{n}/objects/{oid}` | Take back all changes; removes added objects |
| `GET .../objects/{oid}/source?size=` and `/extract` | The whole picture for the screen, or as a file |
| `GET /api/documents/{id}/images` | All pictures, and scanned pages still to be searched |
| `GET /api/documents/{id}/images.zip` | Every different picture once |
| `POST /api/documents/{id}/assets` | Upload a replacement; `GET .../assets/{key}` shows it |
| `GET /api/documents/{id}/pages/{n}/image?without={oid}` | The page with one picture left out |
| `GET /api/documents/{id}/pages/{n}/image?label=1` | The page as an export shows it, for Preview |

`POST /api/documents` takes an optional `password` and answers 401 when one is needed.
