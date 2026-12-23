"""Check shipped R215 bytes and source-manifest bytes, keeping the archive intact.

python verify_archive.py R215 [--copy NEW_DIRECTORY]

A copy is optional. A file is written only if an exact expected digest can be
reproduced. Candidate transformations change line endings alone.
"""
import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def recovered(data, digest, size, name):
    if len(data) == size and sha(data) == digest:
        return data, "exact"
    if b"\x00" in data:
        raise ValueError(name)
    data.decode("utf-8-sig")
    lf = data.replace(b"\r\n", b"\n")
    if len(lf) == size and sha(lf) == digest:
        return lf, "LF"
    crlf = lf.replace(b"\n", b"\r\n")
    if len(crlf) == size and sha(crlf) == digest:
        return crlf, "CRLF"
    # One short protocol JSON used mixed endings. Search all placements of
    # the minority ending, bounded to avoid unbounded work on other files.
    chunks = lf.split(b"\n")
    n = len(chunks) - 1
    k = len(crlf) - size
    if 0 < k <= 2 and n <= 100:
        for only_lf in itertools.combinations(range(n), k):
            trial = b"".join(x + (b"\n" if i in only_lf else b"\r\n")
                             for i, x in enumerate(chunks[:-1])) + chunks[-1]
            if sha(trial) == digest:
                return trial, "mixed"
    raise ValueError("Digest mismatch after line ending checks: " + name)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("release", type=Path)
    cli.add_argument("--copy", type=Path)
    args = cli.parse_args()
    src = args.release.resolve()
    dst = args.copy.resolve() if args.copy else None
    if dst and (dst.exists() or dst.is_relative_to(src)):
        raise FileExistsError(dst)
    table = (src/"FILES_SHA256.csv").read_bytes()
    # Anchor the manifest independently of the files it indexes.
    if sha(table.replace(b"\r\n",b"\n")) != "fc28f013b018b68ebd1767e95166531e64e5da5355ab0b4bab192bf967ef3ce2":
        raise ValueError("Not the published v1.1.1-r215 manifest")
    items = list(csv.DictReader(table.decode("utf-8-sig").splitlines()))
    if not items or len(set(r["path"] for r in items)) != len(items):
        raise ValueError("Empty manifest or duplicate names")
    files = {}
    methods = {}
    for row in items:
        name = row["path"]
        path = (src/name).resolve()
        if not path.is_relative_to(src) or (dst and not (dst/name).resolve().is_relative_to(dst)):
            raise ValueError(name)
        value, mode = recovered(path.read_bytes(),row["sha256"],int(row["bytes"]),name)
        files[name], methods[name] = value, mode
    datasets = json.loads(files["DATA_MANIFEST.json"])["datasets"].values()
    data_modes = Counter()
    for row in datasets:
        if sha(files[row["path"]]) != row["sha256"]:
            raise ValueError(row["path"])
        data_modes[methods[row["path"]]] += 1
    if dst:
        dst.mkdir(parents=True,exist_ok=False)
        for name, value in files.items():
            path = dst/name
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("xb") as f:
                f.write(value)
        (dst/"FILES_SHA256.csv").write_bytes(table)
    print(json.dumps({"file_checks":Counter(methods.values()), "dataset_checks":data_modes,
                      "line_endings":methods},indent=2))


if __name__ == "__main__":
    main()
