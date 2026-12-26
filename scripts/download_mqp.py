"""Download the Medical Question Pairs dataset (650 kB) and verify its checksum.

The dataset has no licence file, so it stays in the git-ignored data/ directory.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/curai/medical-question-pair-dataset/master/mqp.csv"
SHA256 = "94ecd609a9ca9350e1cff2438aa55a034762f01c1a68732aaae3e4be7b03cf57"
TARGET = Path("data/raw/mqp/mqp.csv")


def main() -> int:
    present = TARGET.exists()
    if present:
        blob = TARGET.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=60) as response:
            blob = response.read()
    if (digest := hashlib.sha256(blob).hexdigest()) != SHA256:
        print(f"checksum mismatch: got {digest}", file=sys.stderr)
        return 1
    if not present:
        TARGET.parent.mkdir(parents=True, exist_ok=True)
        TARGET.write_bytes(blob)
    print(f"{'already present' if present else 'saved'}: {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
