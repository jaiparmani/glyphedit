#!/bin/sh
set -eu
cd "$(dirname "$0")"

# The pinned requirements need Python 3.11 or newer.
supported() {
    "$1" -c 'import sys; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1
}

find_python() {
    for version in 3.12 3.13 3.14 3.11; do
        # Homebrew does not always link versioned Pythons onto PATH.
        for candidate in "python$version" \
            "/opt/homebrew/opt/python@$version/bin/python$version" \
            "/usr/local/opt/python@$version/bin/python$version"; do
            if supported "$candidate"; then
                echo "$candidate"
                return
            fi
        done
    done
    if supported python3; then
        echo python3
        return
    fi
    return 1
}

# Create the environment, or rebuild one made with an older Python.
if ! supported .venv/bin/python; then
    if ! python=$(find_python); then
        echo "GlyphEdit needs Python 3.11 or newer (3.12 recommended)." >&2
        echo "Install it, for example with: brew install python@3.12" >&2
        exit 1
    fi
    "$python" -m venv --clear .venv
fi
if ! cmp -s requirements.txt .venv/installed.txt; then
    .venv/bin/python -m pip install -r requirements.txt
    cp requirements.txt .venv/installed.txt
fi

# The Devanagari recogniser, 8 MB. The other models are downloaded by PaddleOCR.
if [ ! -f models/hindi.onnx ]; then
    .venv/bin/python tools/fetch_models.py models hindi.onnx || {
        echo "Could not download text recognition. The first run needs an internet connection." >&2
        exit 1
    }
fi

# Build the editor when its sources change.
sources=$(cat frontend/package-lock.json frontend/index.html $(find frontend/src -type f | sort) | cksum)
if [ "$(cat frontend/dist/.sources 2>/dev/null)" != "$sources" ]; then
    if ! command -v npm >/dev/null 2>&1; then
        echo "GlyphEdit needs Node.js 20 or newer to build its editor." >&2
        echo "Install it, for example with: brew install node" >&2
        exit 1
    fi
    echo "Building the editor..."
    (cd frontend && npm ci --no-audit --no-fund && npm run build)
    echo "$sources" > frontend/dist/.sources
fi

port=${PORT:-8765}
if .venv/bin/python -c "import socket, sys; s = socket.socket(); s.settimeout(1); sys.exit(s.connect_ex(('127.0.0.1', $port)))"; then
    echo "Port $port is already in use. If that is an older GlyphEdit, stop it with Ctrl+C in its" >&2
    echo "window and run this again, or choose another port: PORT=8766 sh run.sh" >&2
    exit 1
fi

# The first run downloads the text recognition models (about 140 MB) and indexes fonts.
echo "Preparing text recognition and fonts..."
.venv/bin/python -c "from app import warm_up; warm_up()" >/dev/null 2>.venv/prepare.log || {
    tail -5 .venv/prepare.log >&2
    echo "Could not prepare text recognition. The first run needs an internet connection." >&2
    exit 1
}
echo "GlyphEdit is ready: http://127.0.0.1:$port"
exec .venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port "$port" --log-level warning
