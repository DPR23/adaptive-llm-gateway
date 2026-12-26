"""Download the MiniLM ONNX model (83 MB) and verify its checksum."""

from __future__ import annotations

import hashlib
import io
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
TARGET = Path(os.environ.get("LLMGATE_MODEL_DIR", "models")) / "all-MiniLM-L6-v2"
WANTED = {"onnx/model.onnx": "model.onnx", "onnx/tokenizer.json": "tokenizer.json"}


def main() -> int:
    if all((TARGET / name).exists() for name in WANTED.values()):
        print(f"already present: {TARGET}")
        return 0
    with urllib.request.urlopen(URL, timeout=300) as response:
        blob = response.read()
    if (digest := hashlib.sha256(blob).hexdigest()) != SHA256:
        print(f"checksum mismatch: got {digest}", file=sys.stderr)
        return 1
    TARGET.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
        for member, name in WANTED.items():
            source = archive.extractfile(member)
            assert source is not None
            (TARGET / name).write_bytes(source.read())
    print(f"saved to {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
