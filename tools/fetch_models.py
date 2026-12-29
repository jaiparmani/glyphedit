"""Download recognition models and check them.

    python tools/fetch_models.py models              everything the server needs
    python tools/fetch_models.py models hindi.onnx   only the Devanagari recogniser, for run.sh

The converted models come from the published site. The Devanagari one (PP-OCRv5, Apache 2.0) comes
from PaddlePaddle in the form they publish.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

SITE = "https://jaiparmani.github.io/glyphedit/models/"
HINDI = ("https://huggingface.co/PaddlePaddle/devanagari_PP-OCRv5_mobile_rec_onnx/resolve/"
         "251aec19e36739540d35e2cc943f6aa7503b98e5/inference.onnx")
FILES = {
    "hindi.onnx": "cb789212ce96c69d3e74728ae4309d179281d68cb3945d0616b67cafab41c986",
    "characters.txt": "f7aa897ca828a4c7c9e2739c30f9161a33306d532f020bcdb91dcfb664a5507e",
    "det.onnx": "94ae8dd535cb6710968b62f62d921643d4231c83511fbdd30becd793645c113a",
    "ori.onnx": "7ff8505550fd8962e3203b98a8a451e5c310cfe0e6258955d0c97c207ea5513a",
    "rec.onnx": "16b5505be525961c8270191c9bff6d996bbbdae7af0f0f3846b2c2021469f0bf",
}


def main(folder, names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names or FILES:
        wanted = FILES[name]
        with urllib.request.urlopen(HINDI if name == "hindi.onnx" else SITE + name, timeout=120) as answer:
            data = answer.read()
        if hashlib.sha256(data).hexdigest() != wanted:
            raise SystemExit(f"{name} is not the expected file.")
        (folder / name).write_bytes(data)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "models"), sys.argv[2:])
