# Known limitations

## Reading
- **Hindi and other non-Latin scripts are not read in scans.** The Devanagari fonts are bundled, but recognition is set to English and new letters are drawn without the shaping Hindi needs. PDFs with real Hindi text can be opened; changing that text is untested.
- On held-out pages 98% of words are read correctly, below the 99% goal. An old-style “0” can be read as “o”, and widely spaced capitals can get spaces between the letters. Check the text before you rely on it; **Misread?** corrects it.
- Handwriting, strong motion blur and very small text are not supported.
- Confidence is known per line, not per letter.

## Typefaces
- The right name can come first only for fonts that are bundled or installed. Otherwise you get the closest five and a “not sure” notice. Verdana and Trebuchet MS have no free twin.
- On low-resolution scans the weight is right for 92% of lines, below the 97% goal.
- Rough surfaces such as wood can show a slightly smoother patch where taller old letters were.
- Lines that bend more than once are treated as one curve.

## PDFs
- Text inside nested graphics (form XObjects), in unusual encodings, on signed pages or along a slope can be seen but not rewritten.
- When a letter is missing from the PDF's own font, the whole line is set in the full font you agree to.
- If a scan already has a hidden text layer, that layer keeps the old wording.
- A covered part of a scan can be recovered from the PDF. Do not use GlyphEdit for redaction.

## Phones
- Tested on the iPhone 17e **Simulator** with iOS 27.2 and in emulated WebKit. No physical iPhone was tested, and no iPhone 16e simulator was available. Pinch was tested only in emulation. Picking a PDF in Files and slow networks were not tested in the Simulator.

## Hosted version
- One person per server. Sessions end when it restarts, and without a volume documents go with it.
- It looks for text at up to 1600 px, so very small print on large scans is found less often than in the desktop version. The browser version does the same.

## Speed
- Matching later lines takes more processor time than before (median 0.6 s, was 0.3–0.5 s).
- Replacing one word 18 times on one page takes about 10 s.

## Development
- `npm audit` reports problems in the test runner only, not in what is shipped.
