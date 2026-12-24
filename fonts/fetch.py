"""Maintainer tool: download the bundled open-source fonts. The app never runs this."""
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
""".split()
STYLES = ("Regular", "Bold", "Italic", "BoldItalic", "Black", "Medium", "SemiBold")


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def main():
    tree = json.loads(get("https://api.github.com/repos/google/fonts/git/trees/main?recursive=1"))
    files = [t["path"] for t in tree["tree"] if t["type"] == "blob"]
    sources = {"repository": "https://github.com/google/fonts", "commit": tree["sha"], "files": []}
    for family in FAMILIES:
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
                                % (tree["sha"], urllib.parse.quote(f))))
            sources["files"].append(f)
    (HERE / "SOURCES.json").write_text(json.dumps(sources, indent=1) + "\n")


main()
