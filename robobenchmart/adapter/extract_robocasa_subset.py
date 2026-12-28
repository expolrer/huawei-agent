#!/usr/bin/env python3
"""Fetch only named RoboCasa asset prefixes from the official ZIP on relay 6."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from remotezip import RemoteZip


URL = "https://hf-mirror.com/datasets/haosulab/RoboCasa/resolve/main/robocasa_dataset.zip"
ROOT = "robocasa_dataset/"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", action="append", default=[])
    parser.add_argument("--file", action="append", default=[])
    args = parser.parse_args()
    if not args.prefix and not args.file:
        parser.error("Specify at least one --prefix or --file")
    prefixes = tuple(prefix.rstrip("/") + "/" for prefix in args.prefix)
    files = set(args.file)
    args.output.mkdir(parents=True, exist_ok=True)
    with RemoteZip(URL) as archive:
        members = [info for info in archive.infolist()
                   if not info.is_dir() and info.filename.startswith(ROOT)
                   and (info.filename[len(ROOT):].startswith(prefixes)
                        or info.filename[len(ROOT):] in files)]
        print(f"selected={len(members)} bytes={sum(info.file_size for info in members)}", flush=True)
        for info in members:
            relative = Path(info.filename[len(ROOT):])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe archive path: {info.filename}")
            destination = args.output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            payload = archive.read(info)
            if len(payload) != info.file_size:
                raise ValueError(f"Size mismatch: {relative}")
            expected = hashlib.sha256(payload).hexdigest()
            if destination.exists():
                if hashlib.sha256(destination.read_bytes()).hexdigest() != expected:
                    raise FileExistsError(f"Existing content differs: {destination}")
            else:
                destination.write_bytes(payload)
            print(f"{relative} sha256={expected}", flush=True)


if __name__ == "__main__":
    main()
