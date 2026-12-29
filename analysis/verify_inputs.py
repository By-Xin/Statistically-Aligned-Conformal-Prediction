"""Check the local text, model or regression snapshots against the original manifest."""

import argparse
from hashlib import sha256
from pathlib import Path


def group(name):
    if name in ("vader.tar.gz", "yelp.parquet"):
        return "raw"
    if name.startswith("mini/") or "/" not in name:
        return "model"
    return "uci"


def verify(options):
    manifest = Path(__file__).with_name("input_checksums.txt")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        directory = getattr(options, group(name))
        if directory is None:
            continue
        path = directory / name
        if not path.is_file():
            raise SystemExit(f"Missing input {path}")
        digest = sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise SystemExit(
                f"Snapshot differs from the study input for {path}. Check the dataset or model version."
            )
        print("Verified", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for folder in ("uci", "raw", "model"):
        parser.add_argument("--" + folder, type=Path)
    args = parser.parse_args()
    if not any(vars(args).values()):
        parser.error("Select one or more of --uci, --raw, --model")
    verify(args)
