"""Download the BFCL files round 8 ran on into third_party/bfcl/.

    python third_party/fetch_bfcl.py               # from the repository root
    python third_party/fetch_bfcl.py --dest DIR    # somewhere else (DIR needs SHA256SUMS)

Round 8 used 72 files of the Berkeley Function Calling Leaderboard (gorilla repository, commit
6ea5797, the code of PyPI bfcl-eval 2026.3.23; Apache License 2.0), copied unchanged into
third_party/bfcl/ while it ran. This repository keeps only their notes (VENDORED.md) and their
SHA-256 list (SHA256SUMS). This script downloads each listed file at that commit from GitHub,
checks it against SHA256SUMS and writes it in place; a file already there with the right hash is
left alone. Then the folder is the one round 8 ran on, and the digest PREREG_ROUND8.md lists for it
(Files, vendored sources) is printed and compared.
"""

import argparse
import hashlib
import os
import sys
import time
import urllib.request
from pathlib import Path

COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
RAW = f"https://raw.githubusercontent.com/ShishirPatil/gorilla/{COMMIT}"
PREREG_DIGEST = "798cec9a63071f4848af6d53ea6ec98d97cc290ec2647563e2781f2ae7324314"
HERE = Path(__file__).resolve().parent


def url_for(rel):
    """LICENSE is the gorilla repository's root licence; the rest is the package directory."""
    if rel == "LICENSE":
        return f"{RAW}/LICENSE"
    return f"{RAW}/berkeley-function-call-leaderboard/{rel}"


def fetch(url, tries=4):
    req = urllib.request.Request(url, headers={"User-Agent": "bfcl-fetch/1.0"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def folder_digest(dest):
    """PREREG_ROUND8.md's digest, as if the folder were third_party/bfcl/ under the repo root:
    find ... -type f ! -path '*/__pycache__/*' ! -name .DS_Store | LC_ALL=C sort | shasum -a 256
    on each file, then shasum -a 256 of that listing."""
    paths = []
    for root, dirs, files in os.walk(dest):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            if f != ".DS_Store":
                rel = Path(root, f).relative_to(dest).as_posix()
                paths.append(("third_party/bfcl/" + rel).encode())
    listing = b"".join(
        hashlib.sha256((dest / p.decode()[len("third_party/bfcl/"):]).read_bytes()).hexdigest().encode()
        + b"  " + p + b"\n" for p in sorted(paths))
    return hashlib.sha256(listing).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dest", type=Path, default=HERE / "bfcl")
    args = ap.parse_args()
    dest = args.dest.resolve()
    sums = [line.split(maxsplit=1) for line in (dest / "SHA256SUMS").read_text().splitlines() if line.strip()]
    got = kept = 0
    for want, rel in sums:
        rel = rel.strip()
        path = dest / rel
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == want:
            kept += 1
            continue
        blob = fetch(url_for(rel))
        have = hashlib.sha256(blob).hexdigest()
        if have != want:
            sys.exit(f"{rel}: SHA-256 {have}, expected {want} (from {url_for(rel)}); nothing written for it")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(blob)
        os.replace(tmp, path)
        got += 1
    digest = folder_digest(dest)
    print(f"{len(sums)} files: {got} downloaded, {kept} already there; folder digest {digest}")
    if digest != PREREG_DIGEST:
        sys.exit(f"the folder digest differs from PREREG_ROUND8.md's {PREREG_DIGEST}: is there an extra "
                 f"file in {dest}?")
    print("Same as PREREG_ROUND8.md: the tree round 8 ran on.")


if __name__ == "__main__":
    main()
