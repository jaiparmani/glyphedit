# Accuracy report

Pages are synthetic, so the right answer is known. 60 `dev` pages were used while working. 60 `heldout` pages use other fonts and wording and were only measured, never tuned on. 24 `office` pages use Times New Roman, Arial, Georgia, Verdana, Courier New and Trebuchet MS. Low-resolution and noisy pages are always listed apart. “Before” is `main` at `eb3b16b`. Raw results: `benchmarks/results/`.

## Held-out pages

| | Target | Clean, before | Clean, now | Rough, before | Rough, now |
|---|---|---|---|---|---|
| Right family first (line) | 95% | 97.0% | **99.6%** | 93.2% | **98.8%** |
| Right family in five (line) | 98% | 99.7% | **99.9%** | 99.3% | 98.8% |
| Right family first (one word) | 95% | 81.0% | **98.6%** | 44.2% | **96.6%** |
| Weight (line) | 97% | 90.9% | **100%** | 67.1% | 92.3% ✗ |
| Italic or upright (line) | | 95.5% | **100%** | 97.3% | **99.4%** |
| Median size error | 3% | 1.08% | **0.46%** | 4.08% | **1.69%** |
| Median baseline error | 1 px | 0.18 px | **0.08 px** | 0.38 px | **0.24 px** |
| Edited word, likeness to a fresh print (1 = same) | | 0.641 | **0.929** | 0.629 | **0.877** |
| Edits with over 15% too much or too little ink | 0 | 28.0% | **0%** | 37.5% | 3.8% |
| Characters read | 99.5% | 98.64% | **99.67%** | 94.73% | **99.75%** |
| Words read | 99% | 92.2% | 97.9% ✗ | 83.6% | 98.4% ✗ |
| Lines in reading order | | 89.2% | **96.8%** | 98.0% | 98.4% |
| Exports exact | 100% | 100% | 100% | 100% | 100% |

✗ marks a missed target. Most remaining reading errors on held-out pages are two: an old-style “30” read as “3o”, and widely spaced capitals split into “L U N C H”. They were left alone, because fixing errors seen in the held-out set would make it worthless as a test. An export counts as exact when the picture stored in the PDF equals the page on screen, pixel for pixel, and PDFium draws it the same.

## Development pages

| | Clean, before | Clean, now | Rough, before | Rough, now |
|---|---|---|---|---|
| Right family first (line) | 91.4% | 100% | 77.7% | 94.8% |
| Bold or regular (line) | 91.8% | 100% | 77.7% | 95.5% |
| Characters read | 98.41% | 100% | 95.11% | 99.84% |
| Words read | 88.4% | 100% | 83.2% | 99.7% |

Reading is clearly better here than on the held-out pages, so the rules fit these pages best. Trust the held-out numbers.

## Hindi and mixed pages

Synthetic pages in Devanagari, with English words and numbers mixed in. 60 `hindi-dev` pages (Noto Sans Devanagari, Martel, Hind, Eczar) were used while working. 60 `hindi-heldout` pages use other fonts (Mukta, Noto Serif Devanagari, Laila, Yantramanav, Poppins) and other wording. Nothing was tuned on them. Reading was measured once, after the code was finished; fonts and edits again after merging `main`. Before this work no Hindi line was read.

| Held-out | Clean | Rough |
|---|---|---|
| Characters read, all lines | 98.85% | 97.81% |
| Words read, all lines | 94.4% ✗ | 90.2% ✗ |
| Words read, Hindi lines | 93.5% | 89.5% |
| Words read, mixed lines | 96.4% | 89.5% |
| Words read, English lines on these pages | 99.0% | 100% |
| Right family first (line) | 98.0% | 92.7% |
| Bold or regular (line) | 99.6% | 84.4% |
| Median size error | 0.50% | 1.32% |
| Median baseline error | 0.13 px | 0.22 px |
| Edited word, likeness to a fresh print | 0.900 | 0.883 |
| Edits with over 15% too much or too little ink | 4.3% | 11.5% (3 of 26) |

Development pages, clean and rough: 99.2% and 98.7% of characters, 96.6% and 93.4% of words, the right family first in 99.3% and 100% of lines.

171 of 690 held-out lines are not exact. In 39 of them the only fault is a dash “–” read as “-”, in 23 only the dot under a letter (ज़ read as ज), in 3 only a space. Rough pages are few (13), so their numbers are uncertain.

The server and browser settings (up to 1600 px, tiles of 640 px) read 98.71% of characters and 93.7% of words on clean held-out pages, 97.89% and 90.8% on rough ones.

**English is unchanged.** On held-out pages, `main` with and without Hindi chose the same font for every word and made every edit the same. Reading gives the same numbers as above: 99.67% and 99.75% of characters, 97.9% and 98.4% of words. The second recogniser adds about a tenth to the processor time of reading a page, which is within the noise of the measurement.

## Office fonts

Clean pages, by line: family first 34.0% → 54.6%, bold or regular 74.5% → 97.4%, no page crashes (one did). Commercial fonts are not bundled, so a free twin counts as right.

| Font | Right |
|---|---|
| Times New Roman → Tinos | 34 of 34 |
| Courier New → Courier Prime | 34 of 34 |
| Arial → Arimo | 65 of 67 |
| Georgia → Gelasio | 15 of 23 |
| Verdana, Trebuchet MS | 0 of 113: no free twin exists |

With the real fonts installed on the computer, they are offered as well; that case was not part of this benchmark.

## Server and browser version

These use the same models converted to ONNX, at up to 1600 px, in tiles of 640 px. Held-out pages: 99.68% of characters and 98.0% of words when clean, 99.75% and 98.4% when rough. The server's settings until now reached 98.85% and 96.3%, 98.73% and 96.8%. This was measured with the desktop build of onnxruntime; the browser's own runtime was only checked by hand.

## Showcase scenes

Eight hard photographs and scans, read with real OCR and only bundled fonts. The right typeface came first in all eight. Likeness of the edited line to a fresh print: guest card 0.985, photocopy 0.973, timetable 0.924, crumpled paper 0.920, shadow 0.863, jar 0.853, night 0.842, wooden sign 0.701. Wood grain and noise are random, so part of the last ones cannot be matched by any method.

## Speed and memory

`benchmarks/speed.py`, bundled fonts and those of the Mac, one request at a time. Other programs were running, so processor time is the fairer number.

| | Before | Now |
|---|---|---|
| Match the first line of a page (processor, median) | 0.44–0.50 s | 0.48 s |
| Match another line (processor, median) | 0.32–0.49 s | 0.59 s |
| Match another line (processor, 95th) | 0.60–0.72 s | 1.19 s |
| Save an edit | 0.01 s | 0.01 s |
| Page picture visible while text is read | up to 65 s | 0.1 s |
| Peak memory, matching and editing | 535 MB | 483 MB |
| Peak memory of the server container with OCR (Intel image, emulated) | 1,484 MB, two pages | 911 MB, six pages, limit 1 GB. With Hindi: 949 MB, six pages, four of them Hindi |
| The same server without emulation, on ARM | reached the 1 GB limit after 14 pages (version b506989 with part of the fix) | 720 MB, 11 pages, level at about 180 MB between pages |

Matching does more work than before and is slower on later lines. That is the price of the accuracy above.

## Repeat

```sh
.venv/bin/python benchmarks/run.py type --split heldout
.venv/bin/python benchmarks/run.py ocr --split heldout
.venv/bin/python benchmarks/run.py export --split heldout
.venv/bin/python benchmarks/speed.py
.venv/bin/python benchmarks/run.py ocr --split hindi-heldout
.venv/bin/python benchmarks/run.py type --split hindi-heldout
```
