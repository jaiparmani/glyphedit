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
exec .venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8765
