"""Waiting times and memory of a version, one request at a time on an idle machine.

    python benchmarks/speed.py [--root path/to/another/checkout]
"""
import argparse
import re
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def clock():
    """Wall clock and processor time. Other programs disturb the second far less."""
    return time.perf_counter(), time.process_time()


def elapsed(began):
    return [b - a for a, b in zip(began, clock())]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(HERE.parent))
    parser.add_argument("--pages", type=int, default=8)
    args = parser.parse_args()
    import run
    run.setup(args.root, True)
    import numpy as np
    import pages
    from ocr import documents, registry
    from ocr.catalog import catalog
    catalog.ensure()
    took = dict(first=[], again=[], save=[])
    for number in range(args.pages):
        page = pages.make("heldout", number)
        registry.override("ocr", run.Truth(page))
        doc = documents.store.create(documents.png(page.image), "page.png")
        lines = [r for r in doc.regions(0) if r["level"] == "line" and re.search("[a-z]{4}", r["text"])][:4]
        for k, line in enumerate(lines):
            began = clock()
            doc.typography(0, line["id"])
            took["again" if k else "first"].append(elapsed(began))
        for line in lines[:2]:
            began = clock()
            doc.edit(0, line["id"], re.sub("[a-z]{4}", "news", line["text"], count=1) + "s")
            doc.current(0)
            took["save"].append(elapsed(began))
    for name, values in took.items():
        for kind, column in zip(("wall", "processor"), np.array(values).T):
            print(f"{name:6} {kind:9} median {np.median(column):.2f} s, "
                  f"95th {np.percentile(column, 95):.2f} s  (n={len(column)})")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"memory peak {peak / (1e6 if sys.platform == 'darwin' else 1e3):.0f} MB")


if __name__ == "__main__":
    main()
