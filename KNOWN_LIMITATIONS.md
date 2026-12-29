# Known limitations

## Reading
- **Hindi is read less surely than English.** On held-out pages 94% of words are right when clean and 90% when rough. Common faults: a dash “–” read as “-”, a missing dot (ज़ read as ज), and lost signs above or below letters in small print. Check the text before you rely on it.
- **Other scripts are not read.** Gujarati, Punjabi and Bengali look similar enough that a line may come out as wrong Hindi. Such lines are marked “Unsure”. Marathi, Nepali and Sanskrit use the same letters but were not tested.
- In Hindi lines, a number printed in Devanagari digits can come out in Western digits with the same value, or the reverse.
- On held-out pages 98% of words are read correctly, below the 99% goal. An old-style “0” can be read as “o”, and widely spaced capitals can get spaces between the letters. Check the text before you rely on it; **Misread?** corrects it.
- Handwriting, strong motion blur and very small text are not supported.
- Confidence is known per line, not per letter.

## Typefaces
- The right name can come first only for fonts that are bundled or installed. Otherwise you get the closest five and a “not sure” notice. Verdana and Trebuchet MS have no free twin.
- On low-resolution scans the weight is right for 92% of lines, below the 97% goal.
- Rough surfaces such as wood can show a slightly smoother patch where taller old letters were.
- Lines that bend more than once are treated as one curve.

- In a Hindi line, one font family is matched for the whole line. If the English words in it were set in another family, changed English words can look slightly different.
- On low-resolution Hindi scans, bold or regular is right for 84% of lines, and 3 of 26 test edits came out over 15% too light or too dark.

## PDFs
- Hindi in the real text of a PDF can only be shortened or rearranged where no new letter shapes are needed. The Hindi work covers scans and pictures.
- Text inside nested graphics (form XObjects), in unusual encodings, on signed pages or along a slope can be seen but not rewritten.
- When a letter is missing from the PDF's own font, the whole line is set in the full font you agree to.
- If a scan already has a hidden text layer, that layer keeps the old wording.
- A covered part of a scan can be recovered from the PDF. Do not use GlyphEdit for redaction.

## Phones
- In the browser version, photos over 12 megapixels are opened at a smaller size, and exports have that size. The chosen file is not changed.
- In the browser version, text is read on one processor core, because the graphics path needs over 2 GB. A photo takes well over ten seconds to read. Phones with little free memory may still close the page.
- Tested on the iPhone 17e **Simulator** with iOS 27.2 and in emulated WebKit. No physical iPhone was tested, and no iPhone 16e simulator was available. Pinch was tested only in emulation. Picking a PDF in Files and slow networks were not tested in the Simulator.

## Hosted version
- One person per server. Sessions end when it restarts, and without a volume documents go with it.
- It looks for text at up to 1600 px, so very small print on large scans is found less often than in the desktop version. The browser version does the same.

## Speed
- The browser version loads its engine on every visit, which takes some seconds even when everything is cached.
- Matching later lines takes more processor time than before (median 0.6 s, was 0.3–0.5 s).
- Replacing one word 18 times on one page takes about 25 s of processor time, and longer on a busy computer. It took about 10 s before the more natural printing was added.

## Development
- `npm audit` reports problems in the test runner only, not in what is shipped.
