# Audit

An end-to-end audit of GlyphEdit, December 2026. Severity: **P0** corrupts what the person sees or loses work, **P1** breaks a main task, **P2** makes one worse, **P3** minor. Every finding was reproduced on synthetic pages. Numbers are in [ACCURACY_REPORT.md](ACCURACY_REPORT.md), tests in [TEST_REPORT.md](TEST_REPORT.md).

## The life of a document

`frontend/src/api.ts` uploads → `ocr/api.py` → `Document.create` checks size and type, turns the page upright, writes the source once and never changes it → `detect` reads text (PDF text if there is any, else OCR) → `layout.py` makes words, lines, paragraphs → `fontmatch.py` ranks fonts → `paint.py` erases old ink and draws new → `export.py` writes PNG, JPEG or PDF. Edits are stored as a list of snapshots; pages are always drawn again from the source, so undo cannot drift.

## The reported bug: “Breakfast”

![The same edit before and after](docs/img/breakfast.png)

Repeat: open the card made by `scenes.guest()` in `showcase/scenes.py`, change `7:00 to 10:30` to `6:45 to 11:15`. In the old version the new times were too heavy, “11:15” left the baseline and “served” moved. There were eight separate causes:

| Cause | Where | Severity | Fix |
|---|---|---|---|
| One style was chosen for a whole line, so a bold label and regular text ended up as one weight | `ocr/engines/fontmatch.py` | P0 | One family per line, one face per word, chosen together |
| Lost spaces were “restored” inside times and numbers (`7:00` → `7: 00`): 90 lines damaged in the benchmark | `ocr/layout.py` | P0 | Spaces are restored only where the gap is as wide as a space |
| Letters were reused from words of another weight | `ocr/paint.py` | P1 | Each reused letter must carry the right amount of ink for its own word |
| The fonts most office documents use were missing | `fonts/` | P1 | Free fonts with the same measurements: Tinos, Arimo, Cousine, Carlito, Caladea, Gelasio |
| A longer word ran into the next one | `ocr/documents.py` | P1 | Changed words push the rest of the line along |
| The similarity score ignored stroke weight | `fontmatch.py` | P1 | Outline and ink are compared separately |
| Ink boxes were 0.3 px off; font measurements were rounded to 1/100 em | `typography.py`, `catalog.py` | P2 | Measured at sub-pixel precision |
| Shortening an edit left old ink in the preview | `documents.py` | P1 | The preview covers both versions |

## Findings

| # | Area | Finding | Severity | Status |
|---|---|---|---|---|
| 1 | Reading | A page without text gave “Internal server error” and “Could not find text on this page”: the recogniser leaves fields out of its answer (`KeyError`, `ocr/engines/paddle.py`) | P1 | Fixed |
| 2 | Reading | The page picture waited for OCR to finish, up to 65 s, which looked like a hang | P1 | Fixed: shown in about 0.1 s |
| 3 | Reading | Wide gaps in tables collapsed into one space | P1 | Fixed |
| 4 | Reading | Misread text could not be corrected without editing the page | P1 | Fixed: kept apart from the page, and in the export record |
| 5 | Reading | Only Latin letters were read in scans | P1 | Hindi is read and edited. Other scripts are open, see limits |
| 5a | Reading | The orientation step turned correct lines upside down, so “PARKING” became “AN”. This caused most reading errors on rough scans, and lost whole lines | P0 | Fixed: doubtful lines are read both ways round |
| 5b | Reading | Lines of pages scanned sideways were listed in the wrong order | P2 | Fixed |
| 6 | Reading | A confidence value exists per line, not per letter | P3 | Open; uncertain lines are marked |
| 7 | Type | No warning when no font fits well | P1 | Fixed: “not sure” is shown with five candidates |
| 8 | Type | A speck touching a word narrowed the gap after an edit | P2 | Fixed |
| 9 | PDF text | A letter missing from the PDF's cut-down font refused the edit | P1 | Fixed: offers the full font, changes nothing before you agree |
| 10 | PDF text | Text inside nested graphics is view-only | P2 | **Open** |
| 11 | Pictures | On crooked scans the outline was upright and cut pale edges | P1 | Fixed |
| 12 | Editor | No find and replace, reset, thumbnails, share or retry | P2 | Added |
| 13 | Editor | Official records could only be blocked | P2 | Added: visible notes, original kept |
| 14 | Phone | Chosen text was hidden behind the panel; typing in tiny text; turning the phone did not refit; hover styles stuck | P1 | Fixed |
| 15 | Server | Plain “Internal server error”, no request numbers, no logs | P1 | Fixed: clear messages with a number; logs hold no document text |
| 16 | Server | `/api/health` could block; nothing said whether OCR works | P1 | Fixed: `/api/health` and `/api/ready` |
| 17 | Server | Temporary files were never cleaned up; broken files could trip `assert` | P2 | Fixed |
| 18 | Server | Two processes sharing the font cache could crash | P2 | Fixed |
| 19 | Client | A short interruption showed “Cannot reach GlyphEdit” | P1 | Fixed: reads are retried, changes never sent twice |
| 20 | Memory | 1,024 open fonts were kept, up to 860 MB in total | P1 | Fixed: 483 MB |
| 20a | Hosted | The live version needed about 1.5 GB for a page in the same test, more than its 1 GB container, so it may be stopped at any time. A likely cause of “Cannot reach GlyphEdit” | P0 | Fixed: PaddlePaddle replaced by the ONNX models on the server, detection in tiles, 911 MB |
| 20c | Hosted | Pages stayed in memory after use, about 30 MB each, so the server ran out after some 14 pages | P0 | Fixed: 11 pages in a row stay level at about 180 MB, peak 720 MB |
| 20d | Hosted | Reading the font of a huge letter took about 480 MB for a moment | P1 | Fixed: the server looks for clean paper close by only |
| 20b | Browser | Finding text needed about 1 GB in one step, a lot for a phone's tab | P1 | Fixed: detection in tiles |
| 21 | Speed | Replacing many words prepared letters that were never used | P2 | Fixed: about a third faster, same pixels |
| 22 | Privacy | The hosted version said “Files stay on this computer” | P1 | Fixed |
| 23 | Release | Three branches had drifted apart; the static build left out `objects/` | P1 | Fixed: merged |
| 24 | Dependencies | Known problems in the test runner only; none in shipped packages | P3 | Open |
| 25 | Export | Text layers already hidden in a scan keep the old wording after an edit | P2 | **Open** |
| 26 | Hosted | Sessions end when the server restarts | P3 | Open |
