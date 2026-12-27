# Image editor plan and checklist

## Design

**Object model** (`objects/model.py`). A page holds text, image, vector, annotation and drawing objects. Each has a stable id, page, quad, visibility, source and modified flag. Image and drawing objects are editable here; text keeps its own editor; vectors and annotations are listed read-only.

**Non-destructive.** An edit is a small record (`quad`, `crop`, `fit`, flips, `opacity`, `hidden`, `asset`) kept in the snapshot. The source file is never changed. Pages are composed again from the source for each version.

**Native edits** (`objects/native.py`). A walker follows the drawing instructions, including nested forms, and records the matrix, clip and graphics state of every image drawn. To change one:

1. leave all open graphics states,
2. draw the image or its replacement with the new matrix,
3. re-enter the same states and continue.

The object keeps its place in the stacking order and can leave its old clip. Forms on the path to a changed image are written out in place for that page only, so other uses do not change.

**Scans.** Pictures found on a scan are drawn as a crop of the scan itself, over a patch that covers the old place. Nothing else on the page is rasterised.

**Frames.** `quad` is the visible frame. `crop` is the part of the source shown in it, as fractions, and may reach outside 0..1 for *contain*. Every fitting option is a rule for `crop`.

## Checklist

- [x] M0 Audit and plan
- [x] M1 Native detection, extraction, replacement, transforms
- [x] M2 Scan and hybrid regions, manual regions
- [x] M3 Assets, API, history, export, provenance, passwords
- [x] M4 Editing modes, handles, floating toolbar, replacement options
- [x] M5 Images panel, ZIP, filters, batch replacement
- [x] M6 Guides, snapping, numeric fields, shortcuts, recovery, dark mode, phone layout
- [x] M7 Lazy loading, cancellation, large documents
- [x] M8 Tests with a second renderer, browser and iPhone Simulator

## Tested

- 14 kinds of generated PDF: single, several overlapping, repeated, transparent, rotated page and picture, offset origin with a larger unit, clipped and mirrored, nested forms, inline, scanned, hybrid, mixed page sizes, 120 pages, and password-protected. Results are compared in MuPDF and PDFium, including that nothing outside the edit changes.
- Desktop browser (Chromium only): select, move, resize, rotate, flip, crop, duplicate, delete, replace one or all, HEIC, extract, ZIP, compare, searching scanned pages, undo and redo of a whole session, paste, drop, drawing, passwords, both themes. Desktop Safari and Firefox were not tested.
- Static build without a server (Chromium, local copy): finding pictures on a scan, replacing one with HEIC, thumbnails, ZIP, PDF export, preview, and reopening after a reload.
- iPhone Simulator (iPhone 18 Pro, Safari): selecting, moving, pinch zoom, replacing from the photo library, Images panel, export dialog.

## Open

- A physical iPhone cannot reach the app: the server only listens on this computer, by design.
- Vector art and annotations are in the object model but read-only.
- Region detection on scans is contrast-based. It was tested on generated scans, not on a collection of real ones. Pale pictures on white paper can be missed; mark those by hand.
