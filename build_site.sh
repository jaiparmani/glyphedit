#!/bin/sh
# Assemble the static site in _site/. Needs the environment run.sh creates and Node.js.
set -eu
cd "$(dirname "$0")"
python=${PYTHON:-.venv/bin/python}

# The converted recognition models are large, so they live on the gh-pages branch, not here.
if [ ! -f models/rec.onnx ]; then
    echo "Fetching the recognition models from the published site..."
    git fetch -q origin gh-pages
    mkdir -p models
    git archive FETCH_HEAD models | tar -x
fi

[ -f models/hindi.onnx ] || "$python" tools/fetch_models.py models hindi.onnx

(cd frontend && [ -d node_modules ] || npm ci --no-audit --no-fund)
(cd frontend && npx tsc --noEmit -p tsconfig.json &&
    npx vite build --base ./ --outDir ../_site --emptyOutDir --logLevel warn)
mkdir -p _site/engine _site/models _site/classic/engine
cp models/* _site/models/
cp pages/*.js _site/

wheel() {
    "$python" -m pip download --quiet --no-deps --only-binary=:all: --dest "$1" \
        "$(grep "^$2==" requirements.txt)"
}
wheel _site/engine pypdf
wheel _site/engine python-multipart
# HarfBuzz joins Hindi letters. Its wheel is made for the Python inside Pyodide.
"$python" -m pip download --quiet --no-deps --only-binary=:all: --dest _site/engine \
    --platform pyemscripten_2025_0_wasm32 --python-version 313 --implementation cp --abi abi3 \
    "$(grep "^uharfbuzz==" requirements.txt)"
(cd _site/engine && printf '{"wheels":["%s","%s","%s"]}\n' \
    pypdf-*.whl python_multipart-*.whl uharfbuzz-*.whl > manifest.json)
"$python" tools/build_pages.py _site/engine

# Versioned addresses stop browsers mixing cached files from different builds.
hash() { cat "$@" | git hash-object --stdin | cut -c1-12; }
version=$(hash _site/engine/*.* _site/worker.js _site/reader.js _site/download.js _site/models/*)
sed "s/name=\"engine\" content=\"server\"/name=\"engine\" content=\"browser\" data-version=\"$version\"/" \
    _site/index.html > _site/index.tmp
mv _site/index.tmp _site/index.html
grep -q 'name="engine" content="browser"' _site/index.html

# The classic editor
cp web/* _site/classic/
cp engine.py scan.py rebuild.py service.py _site/classic/engine/
cp _site/engine/pypdf-*.whl _site/classic/engine/
(cd _site/classic/engine && printf '{"pypdf":"%s"}\n' pypdf-*.whl > manifest.json)
version=$(hash web/* engine.py scan.py rebuild.py service.py _site/classic/engine/manifest.json)
sed -e "s/name=\"engine\" content=\"server\"/name=\"engine\" content=\"browser\" data-version=\"$version\"/" \
    -e "s/\"style.css\"/\"style.css?v=$version\"/" \
    -e "s/\"editor.js\"/\"editor.js?v=$version\"/" web/index.html > _site/classic/index.html
grep -q 'name="engine" content="browser"' _site/classic/index.html
cp -R showcase/site _site/showcase
touch _site/.nojekyll
echo "Built _site/"
