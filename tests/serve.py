"""The real app for browser tests, on synthetic pages whose text is known.

    python tests/serve.py 8790
"""
import sys

import conftest                                                                 # noqa: F401
from ocr import documents, registry

registry.override("ocr", conftest.TruthOcr())

if __name__ == "__main__":
    import uvicorn
    from app import app
    documents.store.root = conftest._data / "documents"
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
