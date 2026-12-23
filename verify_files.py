"""Verify combined-release files before reproducing results (standard library only)."""

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def check(base, name, digest, size=None):
    path = (base / name).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise SystemExit(f"Missing or invalid path: {name}")
    if size is not None and path.stat().st_size != int(size):
        raise SystemExit(f"Unexpected size: {name}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise SystemExit(f"SHA-256 mismatch: {name}")


def main():
    with (ROOT / "FILES_SHA256.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r["path"] for r in rows}) != len(rows):
        raise SystemExit("Missing or duplicate manifest entries")
    for row in rows:
        check(ROOT, row["path"], row["sha256"], row["bytes"])
    datasets = json.loads((ROOT / "DATA_MANIFEST.json").read_bytes())["datasets"]
    for entry in datasets.values():
        check(ROOT, entry["path"], entry["sha256"])
    extra = ROOT / "supplement"
    lines = (extra / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for line in lines:
        digest, name = line.split(maxsplit=1)
        check(extra, name, digest)
    print(f"Verified {len(rows)} files, including {len(datasets)} reference inputs "
          f"and {len(lines)} supplementary checksums.")


if __name__ == "__main__":
    main()
