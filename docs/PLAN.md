# Implementation plan

1. Keep `engine.py` as the path for PDFs with real text. Extend `app.py`; keep `run.sh` as the single start command.
2. Prove PaddleOCR on Apple silicon, then build the image path behind replaceable interfaces.
3. Add documents with one persistent history covering both paths.
4. Build the React/Konva editor against the API in [ARCHITECTURE.md](ARCHITECTURE.md).
5. Generate synthetic clippings, posters, magazine pages, rotated and photographed pages with known text and fonts.
6. Test measurement accuracy against that ground truth, then visual regressions, then the running app in a browser.
