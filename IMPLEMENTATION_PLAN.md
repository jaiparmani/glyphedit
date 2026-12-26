# Implementation plan

| Step | Status |
|---|---|
| Read the code and reproduce the reported bug | Done |
| Build a benchmark of 144 synthetic pages; measure the old version first | Done |
| Fonts: one family per line, one face per word, office fonts | Done |
| Reading: spacing, tables, corrections, upside-down lines, turned pages, pages without text | Done |
| Editor: find and replace, reset, notes, share, phone layout | Done |
| PDF text: letters the PDF's font lacks | Done |
| Server: messages, request numbers, health, clean-up, 1 GB container | Done |
| Browser tests in three engines, iPhone Simulator | Done |
| Showcase page | Done |

## Next, most useful first

1. **Hindi in scans.** Needs a Devanagari recogniser and text shaping in `ocr/engines/render.py`; the fonts are already bundled.
2. **Text in nested PDF graphics** (`engine.py`, `index`).
3. **Weight on low-resolution scans**: 92% now, target 97%.
4. **Refresh hidden text layers** of already searchable scans after an edit.
5. **Verdana and Trebuchet look-alikes**, if fonts with a suitable licence turn up.
