"""Archive verified non-Fanta evaluation successes without rerunning a policy."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def eligible(result):
    return all(result.get(key) is True for key in ("success", "environment_success", "body_lock_valid"))


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def archive_experiment(experiment):
    experiment = Path(experiment).resolve()
    protocol_path = experiment / "protocol.json"
    if not protocol_path.exists():
        return None
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("total_rollouts") != 800 or set(protocol.get("items", {})) != {"nivea", "stars", "nestle", "slam"}:
        return None
    destination = experiment / "successful_grasp_videos"
    destination.mkdir(exist_ok=True)
    for results in sorted(experiment.glob("*/results_*.jsonl")):
        parts = results.parent.name.split("_")
        if len(parts) != 3:
            continue
        variant, item = parts[:2]
        if variant not in protocol["checkpoints"] or item not in protocol["items"]:
            continue
        for line in results.read_text().splitlines():
            if not line.strip():
                continue
            result = json.loads(line)
            if not eligible(result):
                continue
            mode = result["mask_mode"]
            seed = int(result["seed"])
            if mode not in ("auto", "oracle") or seed not in protocol["items"][item]["seeds"]:
                raise ValueError("Success is outside the registered evaluation protocol")
            stem = f"{variant}_{item}_{mode}_seed_{seed:06d}"
            source = results.parent / f"seed_{seed:06d}_{mode}.mp4"
            target = destination / f"{stem}.mp4"
            metadata = destination / f"{stem}.json"
            if metadata.exists() and target.is_file():
                continue
            if not source.is_file() or source.stat().st_size == 0:
                raise ValueError(f"Successful trial has no saved video: {source}")
            import cv2
            capture = cv2.VideoCapture(str(source))
            try:
                readable, _ = capture.read()
                info = {"fps": capture.get(cv2.CAP_PROP_FPS),
                        "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))}
            finally:
                capture.release()
            if not readable or info["frames"] < 1:
                raise ValueError(f"Cannot decode successful video: {source}")
            checksum = digest(source)
            if target.exists() and digest(target) != checksum:
                raise ValueError(f"Refusing to overwrite a different video: {target}")
            if not target.exists():
                shutil.copy2(source, target)
            if digest(target) != checksum:
                raise ValueError("Video copy checksum mismatch")
            write_json(metadata, {"video": target.name, "video_sha256": checksum,
                       "source_video": str(source), "source_results": str(results),
                       "variant": variant, "item": item, "seed": seed, "mask_mode": mode,
                       "evaluation_kind": "full_automatic_pipeline" if mode == "auto" else "oracle_mask_controller",
                       "checkpoint": protocol["checkpoints"][variant],
                       "video_info": info, "result": result})
    entries = [json.loads(path.read_text()) for path in sorted(destination.glob("*_seed_*.json"))]
    write_json(destination / "index.json", {"success_video_count": len(entries),
               "source_experiment": str(experiment), "videos": entries,
               "note": "Evaluation successes only; expert demonstrations and failed trials are excluded"})
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    print(archive_experiment(args.experiment))
