"""Summarise results of run.py. Degraded pages (small, noisy) are always listed on their own."""
import numpy as np

DEGRADED = ("small", "noisy")
# Open fonts with the measurements of a commercial one count as that font on the office pages.
# Verdana and Trebuchet MS have no such counterpart.
SAME = {"Times New Roman": {"Tinos"}, "Arial": {"Arimo"}, "Georgia": {"Gelasio"},
        "Courier New": {"Cousine", "Courier Prime"}}


def right(wanted, got):
    return got == wanted or got in SAME.get(wanted, ())


def share(values):
    values = list(values)
    return f"{100 * np.mean(values):5.1f}% ({sum(values)}/{len(values)})" if values else "    –"


def typing(results):
    rows = [w for r in results for w in r["words"]]
    seen = [w for w in rows if not w.get("missing")]
    edits = [e for r in results for e in r["edits"]]
    out = []
    for level in ("line", "word"):
        here = [w for w in seen if w["level"] == level]
        if not here:
            continue
        bold = lambda v: v >= 600
        size = [abs(w["got_size"] / w["size"] - 1) for w in here]
        base = [w["baseline"] for w in here]
        changed = [e for e in edits if e["level"] == level]
        out += [f"  selected by {level}",
                f"    font family top-1      {share(right(w['family'], w['got']) for w in here)}",
                f"    font family top-5      {share(any(right(w['family'], f) for f in w['top5']) for w in here)}",
                f"    bold or regular        {share(bold(w['got_weight']) == bold(w['weight']) for w in here)}",
                f"    weight within 100      {share(abs(w['got_weight'] - w['weight']) <= 100 for w in here)}",
                f"    italic or upright      {share(w['got_italic'] == w['italic'] for w in here)}",
                f"    size error             median {100*np.median(size):.2f}%, 95th {100*np.percentile(size, 95):.1f}%",
                f"    baseline error         median {np.median(base):.2f} px, 95th {np.percentile(base, 95):.2f} px"]
        if changed:
            off = [abs(np.log(max(e["ink"], 1e-3))) for e in changed]
            out += [f"    edited word likeness   mean {np.mean([e['word'] for e in changed]):.3f}, "
                    f"10th {np.percentile([e['word'] for e in changed], 10):.3f}  (n={len(changed)})",
                    f"    edited line likeness   mean {np.mean([e['line'] for e in changed]):.3f}, "
                    f"10th {np.percentile([e['line'] for e in changed], 10):.3f}",
                    f"    ink off by over 15%    {share(o > .15 for o in off)}"]
    crashed = [r for r in results if r.get("crash")]
    out.append(f"  pages that crashed       {len(crashed)}" +
               "".join(f"\n    {r['name']}: {r['crash']}" for r in crashed[:3]))
    out.append(f"  lines not found          {share(bool(w.get('missing')) for w in rows)}")
    took = [s for r in results for s in r["seconds"]]
    if took:
        out.append(f"  font matching            median {np.median(took):.2f} s, 95th {np.percentile(took, 95):.2f} s")
    return out


def reading(results):
    total = lambda key: sum(r[key] for r in results)
    good, pairs = sum(r["order"][0] for r in results), sum(r["order"][1] for r in results)
    return [f"  character accuracy       {100*(1 - total('errors')/total('chars')):.2f}% ({total('errors')} errors in {total('chars')})",
            f"  word accuracy            {100*(1 - total('word_errors')/total('words')):.2f}% ({total('word_errors')} errors in {total('words')})",
            f"  lines in reading order   {100*good/max(1, pairs):.1f}% ({good}/{pairs})",
            *by_script(results),
            f"  time per page            median {np.median([r['seconds'] for r in results]):.2f} s"]


def by_script(results):
    """Hindi, mixed and English lines apart, on pages that have them."""
    rows = [l for r in results for l in r.get("lines", [])]
    if not any(l[0] != "english" for l in rows):
        return []
    out = []
    for name in ("hindi", "mixed", "english"):
        chars, errors, words, wrong = np.sum([l[1:] for l in rows if l[0] == name] or [[0] * 4], 0)
        if chars:
            exact = [l[2] == 0 for l in rows if l[0] == name]
            out.append(f"    {name:8} lines       characters {100*(1-errors/chars):.2f}%, "
                       f"words {100*(1-wrong/words):.2f}%, whole lines {share(exact)}")
    return out


def exporting(results):
    return [f"  successful               {share(r['ok'] for r in results)}",
            *(f"  FAILED {r['name']}: {r.get('error', r)}" for r in results if not r["ok"])]


def text(what, split, results):
    make = dict(type=typing, ocr=reading, export=exporting)[what]
    out = [f"{what} · {split} · {len(results)} pages"]
    for title, group in [("CLEAN", [r for r in results if r["quality"] not in DEGRADED]),
                         ("DEGRADED (low resolution, noise)", [r for r in results if r["quality"] in DEGRADED])]:
        if group:
            out += [f"{title}: {len(group)} pages", *make(group)]
    return "\n".join(out)


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path
    for name in sys.argv[1:]:
        what, split = Path(name).stem.split("-")[:2]
        print(text(what, split, json.loads(Path(name).read_text())))
