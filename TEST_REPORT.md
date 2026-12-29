# Test report

## Hindi, 29 December 2026

An Apple silicon Mac, busy with other work.

| Suite | Result |
|---|---|
| Python (`tests/`, `test_editor.py`) | 400 passed |
| Frontend units, type check, build | 54 passed, no errors |
| Chromium, WebKit, iPhone and iPhone landscape (emulated) | Before merging `main`: 63 passed, 14 skipped, 1 WebKit test failed, which then passed three times out of three alone. After: Chromium and iPhone, 36 passed, “find and replace” ran out of time |
| Firefox, in Linux | 18 passed, 6 skipped. Before, while benchmarks were running, one test ran out of time |
| Built site, a Hindi page read and edited | Works in Chromium |
| Server image with a limit of 1 GB | Six pages read, edited and exported, four of them Hindi. No failed request, 949 MB peak. After the later memory fix: 11 pages without emulation, 720 MB peak; 5 pages with it, 844 MB peak |

“Find and replace” allows 45 seconds for replacing 18 words. With other work on the Mac that took 39 to 72 seconds in `main` without Hindi, and 39 to 96 seconds with it, for nearly the same processor time (24 to 25 and 23 to 27 seconds). The limit was not changed.

Not tested with Hindi: a physical phone, Safari or Firefox with the built site, real scans.

## Audit

27 December 2026, on an Apple silicon Mac, after merging `main`. The Mac was busy with other work throughout.

| Suite | Result |
|---|---|
| Python (`tests/`, `test_editor.py`) | 211 passed, 1 failed on its time limit. That one passed when run alone |
| Frontend units, type check, build | 54 passed, no errors |
| Chromium | 18 passed, 6 skipped |
| WebKit, iPhone and iPhone landscape (emulated) | 45 passed, 8 skipped, 1 failed waiting for fonts. It then passed three times out of three alone |
| Firefox, in Linux | 18 passed, 6 skipped |
| Built site, cold start to a saved edit | Works in Chromium and in the emulated iPhone |
| Server image with a limit of 1 GB | Six documents read, edited and exported. No failed request, 912 MB peak |

Skipped tests are phone tests on desktop projects and the reverse. Python has 115 test functions, up from 83. The browser tests are new.

The time limit that failed is `test_large_document_is_quick` (under 6 seconds; the Mac took 8 to 16 while overloaded). The limit was not changed.

## Tried by hand on the iPhone 17e Simulator, iOS 27.2

Photo upload, the file menu, a photo without text, reading, selecting, typing, saving, reopening, PDF export, the share sheet, going to the background and back, landscape. This was done before the last changes to reading and before the merge; those were checked in emulated WebKit only.

## Not tested

- A physical iPhone, or an iPhone 16e.
- Pinching in the Simulator, choosing a PDF in Files, slow networks.
- The server under real traffic or on a real Intel processor.

## Exports

60 synthetic PDFs were edited and saved (47 for tuning, 13 held out). Text, fonts and page were exact in all, both before and after this work. A brochure PDF from the showcase was compared in PDFium as a second renderer: the average difference from a fresh print is 0.37 of 255 levels.
