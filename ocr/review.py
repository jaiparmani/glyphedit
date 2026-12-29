"""Whole-document actions: corrected transcription, many edits at once, notes and reset."""
import json
import unicodedata

import numpy as np

import service

from . import typography as typo
from .documents import Blocked, Conflict, Missing, _short, cache, now, write
from .layout import _pad, _region
from . import geometry as geo
from .shaping import JOINERS


def _clean(text, limit=5000):
    text = " ".join(unicodedata.normalize("NFC", text).split())
    if len(text) > limit or any(not c.isprintable() for c in text if c not in JOINERS):
        raise ValueError(f"Enter up to {limit:,} printable characters.")
    return text


def correct(doc, n, rid, text):
    """Fix what was read, without changing the page. Later edits then start from the right text.

    The recognised text is kept beside the correction, so the two are never confused.
    """
    text = _clean(text)
    if not text:
        raise ValueError("Enter the text as it is printed.")
    with doc.lock:
        if doc.page(n)["mode"] == "exact":
            raise ValueError("This text comes from the PDF itself, so it needs no correction.")
        regions = [dict(r) for r in doc.regions(n)]
        by_id = {r["id"]: r for r in regions}
        region = by_id.get(rid)
        if region is None:
            raise Missing("That text is no longer on the page. Detect text again.")
        if region["level"] == "paragraph":
            raise ValueError("Correct one line at a time.")
        if (doc._related(n, rid) | {rid}) & set(doc._on_page(n)):
            raise Conflict("This text is already edited. Restore it before correcting it.")
        line = region if region["level"] == "line" else by_id[region["parent"]]
        if region is not line:
            words = [by_id[c]["text"] for c in line["children"]]
            words[line["children"].index(rid)] = text
            text = " ".join(words)
        quad, image = np.array(line["quad"]), doc.original(n)
        measured = typo.measure(image, quad, text, line["sag"])
        if len(measured.words) != len(text.split()):
            raise ValueError("The words could not be found on the page. Check the spaces.")
        children = []
        for k, word in enumerate(measured.words):
            box = geo.sub_quad(quad, word.x0, word.top, word.x1, word.bottom, line["sag"])
            children.append(_region(f"{line['id']}w{k}", "word", word.text, _pad(box, image.shape),
                                    1.0, line["id"]) | dict(corrected=True))
        old = set(line["children"])
        line.setdefault("recognised", line["text"])
        line.update(text=text, confidence=1.0, corrected=True, children=[c["id"] for c in children])
        paragraph = by_id.get(line["parent"])
        if paragraph:
            paragraph["text"] = "\n".join(by_id[c]["text"] for c in paragraph["children"])
        kept = []
        for r in regions:
            if r["id"] in old:
                continue
            kept.append(r)
            if r is line:
                kept += children
        write(doc.folder / f"t{n}.json", json.dumps(kept).encode())
        cache.drop(doc.meta["id"])             # Its fonts were measured with the wrong letters
        doc._guard(kept)
        return kept


def corrections(doc, page=None):
    found = []
    for n in range(len(doc.meta["pages"])) if page is None else [page]:
        path = doc.folder / f"t{n}.json"
        if path.exists():
            found += [dict(page=n + 1, recognised=r["recognised"], corrected=r["text"])
                      for r in json.loads(path.read_text()) if r.get("recognised")]
    return found


def batch(doc, items, label=None):
    """Apply many edits as one step of the history. Either all of them are saved or none."""
    if not 0 < len(items) <= 500:
        raise ValueError("Choose between 1 and 500 changes.")
    with doc.lock:
        if doc.meta["blocked"]:
            raise Blocked(doc.meta["blocked"])
        edits, touched, pairs = dict(doc.snapshot["edits"]), set(), []
        data, fonts = None, {}
        for item in items:
            n, rid, text = item["page"], item["region_id"], item["text"]
            region = doc.region(n, rid)
            if doc.page(n)["mode"] == "exact":
                data = data or doc.pdf_bytes()
                spans = service.spans(data, n)[0]
                x = region["quad"][0]
                scale = doc.page(n)["width"] / service.spans(data, n)[2]
                same = [s for s in spans if s["text"] == region["text"]]
                if not same:
                    raise Conflict(f"“{_short(region['text'])}” could not be found any more.")
                span = min(same, key=lambda s: np.hypot(s["box"][0] * scale - x[0],
                                                        s["box"][1] * scale - x[1]))
                data, font = doc.set_exact(data, n, span["id"], text, item.get("stand_in"))
                if font:
                    fonts[text] = f"{font.family} {font.style}"
                pairs.append([region["text"], text, n])
                continue
            style = item.get("style")
            current = edits.get(f"{n}:{rid}")
            if current and not style:
                style = current["style"]
            region, _, text, quad, style = doc._checked(
                n, rid, text, item.get("quad") or (current or {}).get("quad"), style)
            edits[f"{n}:{rid}"] = doc._record(n, region, text, quad, style) | dict(time=now())
            touched.add(n)
        for n in touched:                      # Drawing first: a failure leaves nothing half done
            doc._compose(n, [e for e in edits.values() if e["page"] == n])
        revision = None
        if data:
            doc.meta["revisions"] += 1
            revision = doc.meta["revisions"]
            write(doc.folder / f"r{revision}.pdf", data)
        doc._push(label or f"Changed {len(items)} texts", items[0]["page"], edits, revision)
        if pairs:
            doc.snapshot["exact_many"] = pairs
            if fonts:
                doc.snapshot["fonts"] = fonts
            doc.save()


def reset(doc, page=None):
    """Take back every change on one page or in the whole document, as a step that can be undone."""
    with doc.lock:
        if page is not None:
            doc.page(page)
            if doc.page(page)["mode"] == "exact" and doc.snapshot["revision"]:
                raise ValueError("Text of this PDF can only be reset for the whole document.")
        keep = lambda items: {k: v for k, v in items.items()
                              if page is not None and v["page"] != page}
        last = doc.snapshot
        edits, objects = keep(last["edits"]), keep(last.get("objects", {}))
        notes = keep(last.get("notes", {}))
        if edits == last["edits"] and objects == last.get("objects", {}) and \
                notes == last.get("notes", {}) and not (page is None and last["revision"]):
            raise ValueError("Nothing has been changed.")
        doc._push("Reset all changes" if page is None else f"Reset page {page + 1}", page or 0,
                  edits, 0 if page is None else None)
        doc.snapshot.update(objects=objects, notes=notes, **({"cleared": True} if page is None else {}))
        doc.save()


def annotate(doc, n, rid, text):
    """Attach a visible correction to some text. The page itself is never altered."""
    text = _clean(text, 500)
    with doc.lock:
        region = doc.region(n, rid)
        notes, key = dict(doc.snapshot.get("notes", {})), f"{n}:{rid}"
        if not text and key not in notes:
            raise ValueError("Enter the correction to show.")
        if text:
            notes[key] = dict(page=n, region_id=rid, quad=region["quad"], original=region["text"],
                              text=text, time=now())
            label = f"Noted “{_short(text)}”"
        else:
            del notes[key]
            label = "Removed a note"
        doc._push(label, n)
        doc.snapshot["notes"] = notes
        doc.save()
