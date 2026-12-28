#!/bin/sh
# Playwright's Firefox does not start on some macOS versions. This runs it in Linux instead,
# against a test server on this machine.
set -e
cd "$(dirname "$0")/.."
GLYPHEDIT_LOG=ERROR ../.venv/bin/python -W ignore ../tests/serve.py 8792 &
server=$!
trap 'kill $server' EXIT
until curl -fs http://127.0.0.1:8792/api/ready >/dev/null; do sleep 1; done
version=$(node -p "require('@playwright/test/package.json').version")
# The app trusts only local addresses, so forward the container's own port to this machine.
docker run --rm --ipc=host -v "$PWD:/work:ro" -w /work -e GLYPHEDIT_URL=http://127.0.0.1:8792 \
  "mcr.microsoft.com/playwright:v$version-noble" sh -c '
    node -e "const n=require(\"net\");n.createServer(a=>{const b=n.connect(8792,\"host.docker.internal\");a.pipe(b).pipe(a);a.on(\"error\",()=>b.destroy());b.on(\"error\",()=>a.destroy())}).listen(8792,\"127.0.0.1\")" &
    sleep 1; npx playwright test --project=firefox --output=/tmp/results '"$*"
