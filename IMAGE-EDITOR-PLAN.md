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
- [ ] M4 Editing modes, handles, floating toolbar, replacement options
- [ ] M5 Images panel, ZIP, filters, batch replacement
- [ ] M6 Guides, snapping, numeric fields, shortcuts, recovery, dark mode, phone layout
- [ ] M7 Lazy loading, cancellation, large documents
- [ ] M8 Tests with a second renderer, browser and iPhone Simulator
