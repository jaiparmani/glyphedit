#!/bin/sh
# Assemble the static site in _site/. Needs the environment run.sh creates.
set -eu
cd "$(dirname "$0")"
rm -rf _site
mkdir -p _site/engine
cp web/* _site/
cp engine.py scan.py rebuild.py service.py _site/engine/
.venv/bin/python -m pip download --quiet --no-deps --only-binary=:all: \
    --dest _site/engine "$(grep '^pypdf==' requirements.txt)"
wheel=$(cd _site/engine && ls pypdf-*.whl)
printf '{"pypdf":"%s"}\n' "$wheel" > _site/engine/manifest.json
# Versioned addresses stop browsers mixing cached files from different builds.
version=$(cat web/* engine.py scan.py rebuild.py service.py _site/engine/manifest.json | git hash-object --stdin | cut -c1-12)
sed -e "s/name=\"engine\" content=\"server\"/name=\"engine\" content=\"browser\" data-version=\"$version\"/" \
    -e "s/\"style.css\"/\"style.css?v=$version\"/" \
    -e "s/\"editor.js\"/\"editor.js?v=$version\"/" web/index.html > _site/index.html
grep -q 'name="engine" content="browser"' _site/index.html
touch _site/.nojekyll
echo "Built _site/"
