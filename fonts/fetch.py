"""Maintainer tool: download the bundled open-source fonts. The app never runs this.

    python fonts/fetch.py                  fetch every family again, from the newest commit
    python fonts/fetch.py ofl/tinos ...    add families, from the commit already in SOURCES.json
"""
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
FAMILIES = """
ofl/playfairdisplay ofl/merriweather ofl/lora ofl/ptserif ofl/sourceserif4 ofl/librebaskerville
ofl/oldstandardtt ofl/crimsontext ofl/ebgaramond ofl/abrilfatface ofl/bodonimoda ofl/dmserifdisplay
ofl/vollkorn ofl/domine ofl/librecaslontext ofl/zillaslab apache/robotoslab
ofl/opensans ofl/roboto ofl/oswald ofl/anton ofl/bebasneue ofl/archivonarrow ofl/montserrat
ofl/lato ofl/worksans ofl/inter ofl/leaguegothic ofl/librefranklin ofl/sourcesans3
ofl/barlowcondensed ofl/fjallaone ofl/courierprime ofl/unifrakturcook ofl/playfairdisplaysc
ofl/arimo ofl/cousine
ofl/tinos ofl/carlito ofl/caladea ofl/gelasio
ofl/poppins ofl/nunito ofl/raleway
ofl/notosansdevanagari ofl/notoserifdevanagari
ofl/hind ofl/mukta ofl/martel ofl/laila ofl/yantramanav ofl/tirodevanagarihindi ofl/eczar
""".split()
# Drop-in metrics for the fonts of ordinary office documents: Arimo is Arial and Helvetica,
# Tinos is Times New Roman, Cousine is Courier New, Carlito is Calibri, Caladea is Cambria and
# Gelasio is Georgia.
STYLES = ("Regular", "Bold", "Italic", "BoldItalic", "Black", "Medium", "SemiBold")


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def main(only):
    saved = HERE / "SOURCES.json"
    old = json.loads(saved.read_text()) if only else {"commit": "main", "files": []}
    tree = json.loads(get("https://api.github.com/repos/google/fonts/git/trees/%s?recursive=1"
                          % old["commit"]))
    files = [t["path"] for t in tree["tree"] if t["type"] == "blob"]
    commit = tree["sha"] if not only else old["commit"]
    sources = {"repository": "https://github.com/google/fonts", "commit": commit,
               "files": [f for f in old["files"] if f.rsplit("/", 1)[0] not in only]}
    for family in only or FAMILIES:
        picked = [f for f in files if f.rsplit("/", 1)[0] == family and (
            f.endswith((".txt",)) and ("OFL" in f or "LICENSE" in f) or
            f.endswith(".ttf") and ("[" in f or f[:-4].rsplit("-", 1)[-1] in STYLES or "-" not in f))]
        if not picked:
            print("missing", family, file=sys.stderr)
        for f in picked:
            if "Merriweather-Italic" in f:  # 4.6 MB for one style
                continue
            out = HERE / f.split("/", 1)[1]
            out.parent.mkdir(exist_ok=True)
            out.write_bytes(get("https://raw.githubusercontent.com/google/fonts/%s/%s"
                                % (commit, urllib.parse.quote(f))))
            sources["files"].append(f)
    saved.write_text(json.dumps(sources, indent=1) + "\n")


main(sys.argv[1:])
