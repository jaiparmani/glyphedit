# Changelog

## 2026-12-29, server memory

- The hosted server no longer grows with every page. It frees finished pages, samples and reading models at once.
- Fonts of very large letters are matched with far less memory.

## 2026-12-29

### Speed and phones (browser version)
- A photo is on screen as soon as it is chosen, while the editor is still loading.
- Phones: the text recognition runs in a worker that ends after each page, PDF tools load only when needed, and large areas are repaired in parts. Opening a photo no longer takes several gigabytes of memory.
- Phones: photos over 12 megapixels are opened at a smaller size, and the editor says so.
- Computers without a usable graphics card read text on several processor cores.
- The first click on a line no longer waits for its background and letters to be prepared.

### Hindi
- Hindi and mixed Hindi and English lines in scans are read, matched to a font and edited, in the desktop, server and browser versions.
- The script is chosen for every line. English lines are read as before.
- Letters are joined properly in new text, with HarfBuzz. A font without the letters is refused with a message.
- Added seven free Devanagari typefaces: Hind, Mukta, Martel, Laila, Yantramanav, Tiro Devanagari Hindi and Eczar.
- Hindi identity, bank and official documents are recognised and not editable, like English ones.
- The server keeps only the recognition models it is using in memory.

## 2026-12-27

### Typefaces and drawing
- Bold, regular and italic words in one line each keep their own style. New words get the weight of the words they replace.
- Added free fonts with the same measurements as Times New Roman, Arial, Courier New, Calibri, Cambria and Georgia, and Devanagari fonts.
- Changing a word moves the rest of its line along instead of running into it.
- Letters are reused only where weight and size agree. Specks no longer narrow a gap.
- “Not sure” is shown when no font fits well.

### Reading
- Doubtful lines are read both ways round, which recovers lines the orientation step had turned upside down.
- Times and numbers are no longer split by added spaces. Wide gaps in tables are kept.
- Pages scanned sideways list their lines in reading order.
- A page without text says so instead of failing. The page is shown while its text is still being read.
- Misread text can be corrected without changing the page.

### PDF
- When a PDF lacks a letter, GlyphEdit names it and offers the full font. Nothing changes until you agree.
- Notes for official records, drawn visibly beside the original. A searchable text layer for scans.

### Editor
- Find and replace with a list of every change, reset for a line, page or document, thumbnails, sharing, retry.
- Phones: the chosen text stays in sight, the page zooms in while you type, and turning the phone refits it.

### Server
- `/api/health` and `/api/ready`, request numbers in error messages, logs without document text, clean-up of old temporary files.
- The server image uses the ONNX models. It reads more accurately and stays under 1 GB.
- Peak memory for editing fell from 535 to 483 MB.

### Site
- A showcase page at `/showcase/` with hard examples beside fresh prints.
