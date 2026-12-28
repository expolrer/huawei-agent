"""Verify or materialize an approved source overlay without starting a worker."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile


BASE_VERSION = "depth_grasp_pilot50_approach_launch_dit_v01"
OUTPUT_NAME = "depth_grasp_pilot50_departure_before_refit_v02"
FILENAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\.py\Z")
HEX = re.compile(r"[0-9a-f]{64}\Z")
MANIFESTS = {"README.txt", "overlay.json", "code_hashes.json"}
REQUIRED = {"queue_depth_grasp_departure_refit.py", "align_depth_grasp_opening.py",
            "train_depth_grasp_rebuilt_dit.py", "evaluate_depth_grasp_rebuilt_scene.py"}


def sha(data):
    return sha256(data).hexdigest()


def check_receipt(hashes):
    if not isinstance(hashes, dict) or any(not isinstance(h, str) or not FILENAME.fullmatch(name)
                                          or not HEX.fullmatch(h) for name, h in hashes.items()):
        raise ValueError("Unexpected filename or SHA256 in the source manifest")


def read_base(base, name):
    file = base / name
    if not file.is_file() or file.resolve(strict=True) != file:
        raise ValueError(f"Expected a regular frozen base file: {name}")
    return file.read_bytes()


def verify(archive_path, expected_archive_sha, base_code):
    if archive_path.stat().st_size > 8 * 1024**2:
        raise ValueError("Unexpected archive size")
    raw_archive = archive_path.read_bytes()
    if not HEX.fullmatch(expected_archive_sha) or sha(raw_archive) != expected_archive_sha:
        raise ValueError("Overlay archive checksum differs from the approved artifact")
    base_code = base_code.resolve(strict=True)
    if base_code.name != "code" or base_code.parent.name != BASE_VERSION:
        raise ValueError("Wrong frozen server base")
    with ZipFile(BytesIO(raw_archive)) as archive:
        members = archive.infolist()
        if len(members) > 128 or sum(info.file_size for info in members) > 8 * 1024**2:
            raise ValueError("Unexpected archive size")
        plan = json.loads(archive.read("overlay.json"))
        manifest_bytes = archive.read("code_hashes.json")
        target = json.loads(manifest_bytes)
        reuse, overlay = plan["reuse"], plan["overlay"]
        for hashes in (target, reuse, overlay):
            check_receipt(hashes)
        if (plan["protocol"] != "departure_refit_v02_source_overlay_v1" or plan["base"] != BASE_VERSION
                or not REQUIRED <= target.keys() or reuse.keys() & overlay.keys() or target != reuse | overlay):
            raise ValueError("Overlay manifest does not describe one complete worker")
        expected = MANIFESTS | {"overlay/" + name for name in overlay}
        if len(members) != len(expected) or set(archive.namelist()) != expected or archive.testzip() is not None:
            raise ValueError("Archive contains unexpected or damaged members")
        base_receipt = read_base(base_code.parent, "code_hashes.json")
        if sha(base_receipt) != plan["base_manifest_sha256"]:
            raise ValueError("Frozen base manifest checksum changed")
        approved = json.loads(base_receipt)
        if any(approved.get(name) != h for name, h in reuse.items()):
            raise ValueError("Overlay tries to reuse files not in the frozen receipt")
        content = {name: read_base(base_code, name) for name in reuse}
        content.update({name: archive.read("overlay/" + name) for name in overlay})
    for name, raw in content.items():
        if sha(raw) != target[name]:
            raise ValueError(f"Source content changed: {name}")
        compile(raw, name, "exec")
    verified = dict(archive_sha256=expected_archive_sha, code_manifest_sha256=sha(manifest_bytes),
                    files=len(content), reused=len(reuse), overlay=len(overlay), worker_started=False)
    return content, manifest_bytes, verified


def prepare(archive_path, expected_archive_sha, base_code, output=None):
    files, manifest, verified = verify(archive_path, expected_archive_sha, base_code)
    if output is None:
        return verified
    if output.name != OUTPUT_NAME:
        raise ValueError("Output must be the dedicated v02 worker directory")
    output.mkdir(mode=0o700, exist_ok=False)
    stage = output / "code"
    stage.mkdir(mode=0o700)
    (output / "tmp").mkdir(mode=0o700)
    for name, raw in files.items():
        with (stage / name).open("xb") as f:
            f.write(raw)
    with (output / "code_hashes.json").open("xb") as f:
        f.write(manifest)
    if any(sha((stage / name).read_bytes()) != sha(raw) for name, raw in files.items()):
        raise ValueError("New worker directory did not survive read-back")
    result = dict(verified, output=str(output.resolve()), ready_for_authenticated_launch=True)
    with (output / "prepared.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--base-code", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="If omitted, verify without writing anything")
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.sha256, args.base_code, args.output)))
