# Working on GlyphEdit

`docs/ARCHITECTURE.md` explains the design. `AUDIT.md`, `KNOWN_LIMITATIONS.md` and `IMPLEMENTATION_PLAN.md` say what is fixed, open and next.

## Commands

```sh
sh run.sh                                              # the app, on port 8765
.venv/bin/python -m pytest -q -n 4 tests test_editor.py
cd frontend && npx tsc --noEmit && npx vitest run
cd frontend && npx playwright test                     # needs `npm run build` first
cd frontend && sh e2e/firefox-in-docker.sh             # Firefox does not start on recent macOS
.venv/bin/python benchmarks/run.py type --split dev    # also: ocr, export; hindi-dev, hindi-heldout
sh build_site.sh                                       # the static site, in _site/
.venv/bin/python showcase/build.py && .venv/bin/python showcase/page.py
```

## Rules

- The source file is never changed. Pages are drawn from it again for every edit.
- Never guess text. A second reading must be surer and not shorter. Never swap a font without saying so.
- Never log the text of documents.
- Use synthetic documents only. Do not commit anyone's files.
- Tune on `dev` and `hindi-dev`. The `heldout` and `hindi-heldout` splits are only for measuring; do not look at their pages to fix things.
- List low-resolution and noisy pages apart from clean ones.
- `showcase/site/index.html` is written by `showcase/page.py`. Its pictures must be real output.
- `tests/test_objects.py::test_large_document_is_quick` has a time limit and can fail on a busy computer. Run it alone before you worry.

## Releases

- `gh-pages` holds the built `_site/` and is the public site.
- `deploy/private-ocr-studio` is deployed by Railway on every push, in a container with 1 GB. Test memory first: `docker build --platform linux/amd64`, then `docker run --memory 1g`.
- `requirements-hosted.txt` must match `requirements.txt` except for the recogniser.
- Run at least 15 pages in a row in that test. A slow leak does not show in six.
