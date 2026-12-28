"""Build a local, source-only overlay for the frozen departure refit worker."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


BASE_VERSION = "depth_grasp_pilot50_approach_launch_dit_v01"
ENTRY_POINTS = ("queue_depth_grasp_departure_refit", "align_depth_grasp_opening",
                "train_depth_grasp_rebuilt_dit", "evaluate_depth_grasp_rebuilt_scene")
FILENAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\.py\Z")
HEX = re.compile(r"[0-9a-f]{64}\Z")


def sha(data):
    return sha256(data).hexdigest()


def source_closure(root, entries=ENTRY_POINTS):
    root = root.resolve(strict=True)
    local = {p.stem: p for p in root.glob("*.py") if FILENAME.fullmatch(p.name)}
    pending = list(entries)
    found = {}
    while pending:
        mod = pending.pop()
        if mod not in local:
            raise ValueError(f"Missing project entry point: {mod}")
        p = local[mod]
        if p.name in found:
            continue
        if not p.is_file() or p.resolve(strict=True) != p:
            raise ValueError(f"Not a regular source file in the project: {p.name}")
        raw = p.read_bytes()
        tree = ast.parse(raw, filename=p.name)
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imports.add(node.module.split(".")[0])
        pending.extend(sorted(imports & local.keys()))
        found[p.name] = raw
    return dict(sorted(found.items()))


def archive_entries(source, base):
    hashes = base["hashes"]
    if (base["dir"] != BASE_VERSION or not hashes or not HEX.fullmatch(base["manifest_sha256"])
            or any(not FILENAME.fullmatch(name) or not HEX.fullmatch(h) for name, h in hashes.items())):
        raise ValueError("Use the verified frozen server-base receipt")
    target = {name: sha(data) for name, data in source.items()}
    reused = {name: h for name, h in target.items() if hashes.get(name) == h}
    changed = {name: h for name, h in target.items() if name not in reused}
    plan = dict(protocol="departure_refit_v02_source_overlay_v1", base=BASE_VERSION,
                base_manifest_sha256=base["manifest_sha256"], reuse=reused, overlay=changed)
    manifest = lambda x: (json.dumps(x, indent=2, sort_keys=True) + "\n").encode()
    readme = (
        "Source-only review artifact. No process is launched by this archive.\n"
        "After approval, use the exact base manifest in overlay.json. Materialize only\n"
        "its listed reuse files and the overlay files in a NEW code directory.\n"
        "Verify every file against code_hashes.json before using the worker. Do not\n"
        "overwrite a frozen tree or run against a different source fit. The worker\n"
        "requires its own authenticated launch receipt, both existing locks, GPU0\n"
        "and the dedicated SSD. It uses the existing server runtime and data.\n"
    )
    return {"README.txt": readme.encode(), "overlay.json": manifest(plan), "code_hashes.json": manifest(target),
            **{f"overlay/{name}": source[name] for name in changed}}


def verify_archive(path, source, base):
    expected = archive_entries(source, base)
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(expected) or archive.testzip() is not None:
            raise ValueError("Overlay archive contains unexpected or damaged entries")
        if any(archive.read(name) != data for name, data in expected.items()):
            raise ValueError("Overlay archive does not match the reviewed sources")
    for name, raw in source.items():
        compile(raw, name, "exec")


def build(root, output, base):
    source = source_closure(root)
    entries = archive_entries(source, base)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            info = ZipInfo(name)
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, data)
    verify_archive(output, source, base)
    plan = json.loads(entries["overlay.json"])
    return dict(path=str(output.resolve()), sha256=sha(output.read_bytes()),
                reused=len(plan["reuse"]), overlay=len(plan["overlay"]), verified=len(source))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(build(args.source, args.output, json.load(sys.stdin))))
