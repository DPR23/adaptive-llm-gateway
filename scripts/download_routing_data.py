"""Download RouteLLM's per-question evaluation outcomes and verify them against pinned checksums.

Source: https://github.com/lm-sys/RouteLLM (Apache-2.0). Files go to data/raw/routellm/, which is
git-ignored; only the checksums are committed.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/lm-sys/RouteLLM/main/routellm/evals"
ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data" / "raw" / "routellm"
CHECKSUMS = Path(__file__).with_name("routing_data.sha256.json")


def source_url(name: str) -> str:
    folder = "mmlu/responses" if name.startswith("mmlu/") else "gsm8k"
    return f"{BASE}/{folder}/{name.removeprefix('mmlu/')}"


def main() -> int:
    expected: dict[str, str] = json.loads(CHECKSUMS.read_text(encoding="utf-8"))
    for name, digest in expected.items():
        path = TARGET / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        with urllib.request.urlopen(source_url(name), timeout=120) as response:
            blob = response.read()
        if (actual := hashlib.sha256(blob).hexdigest()) != digest:
            print(f"checksum mismatch for {name}: got {actual}", file=sys.stderr)
            return 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
        print(f"downloaded {name}")
    print(f"{len(expected)} files verified in {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
