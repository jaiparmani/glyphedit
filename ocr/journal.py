"""Structured log lines. They say what happened and how long it took, never what a document says.

Error messages can quote text from the page, so only the kind of error and the places in the code
are written.
"""
import json
import logging
import os
import sys
import traceback
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
log = logging.getLogger("glyphedit")


def start():
    if not log.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
        log.propagate = False
        log.setLevel(os.environ.get("GLYPHEDIT_LOG", "INFO").upper())


def event(name, level=logging.INFO, **values):
    log.log(level, json.dumps(dict(event=name, **values), default=str))


def trace(exc):
    """Kind of error and where it came from, without its message."""
    frames = traceback.extract_tb(exc.__traceback__)
    own = [f for f in frames if f.filename.startswith(ROOT) and "/.venv/" not in f.filename]
    return dict(error=type(exc).__name__,
                at=[f"{f.filename[len(ROOT) + 1:]}:{f.lineno} {f.name}" for f in (own or frames)[-6:]])
