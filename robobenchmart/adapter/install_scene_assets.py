#!/usr/bin/env python3
"""Install a relay archive only when every file matches official LFS metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path


def expected_metadata(source: Path) -> tuple[str, int]:
    content = source.read_bytes()
    if content.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
        entries = dict(line.split(" ", 1) for line in content.decode().splitlines()[1:])
        return entries["oid"].removeprefix("sha256:"), int(entries["size"])
    return hashlib.sha256(content).hexdigest(), len(content)


def file_digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def install(archive: Path, official_pointers: Path, destination: Path) -> dict:
    report = {"verified_existing": 0, "installed": 0, "conflicts": [], "invalid": []}
    with tarfile.open(archive, "r:*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            relative = Path(member.name)
            if relative.is_absolute() or ".." in relative.parts:
                report["invalid"].append(member.name)
                continue
            pointer = official_pointers / relative
            if not pointer.is_file():
                report["invalid"].append(member.name)
                continue
            expected, size = expected_metadata(pointer)
            target = destination / relative
            if target.exists():
                if target.stat().st_size == size and file_digest(target) == expected:
                    report["verified_existing"] += 1
                else:
                    report["conflicts"].append(member.name)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".verified-stage")
            if temporary.exists():
                report["conflicts"].append(str(temporary))
                continue
            stream = tar.extractfile(member)
            if stream is None:
                report["invalid"].append(member.name)
                continue
            hasher = hashlib.sha256()
            written = 0
            try:
                with temporary.open("xb") as output:
                    for block in iter(lambda: stream.read(1 << 20), b""):
                        output.write(block)
                        hasher.update(block)
                        written += len(block)
                if written != size or hasher.hexdigest() != expected:
                    report["invalid"].append(member.name)
                    temporary.unlink()
                    continue
                temporary.rename(target)
                report["installed"] += 1
            finally:
                stream.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--official-pointers", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    report = install(args.archive, args.official_pointers, args.destination)
    print(json.dumps(report, indent=2))
    if report["invalid"] or report["conflicts"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
