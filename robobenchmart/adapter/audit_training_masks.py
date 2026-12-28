"""Audit complete training episodes without changing labels or training data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import zarr

from validate_all_item_data import validate


PRODUCTS = {
    "fanta": ("PickToBasketContFantaEnv", "FantaSaborNaranja2L"),
    "nivea": ("PickToBasketContNiveaEnv", "NiveaBodyMilk"),
    "stars": ("PickToBasketContStarsEnv", "NestleHoneyStars"),
    "nestle": ("PickToBasketContNestleEnv", "NestleFitnessChocolateCereals"),
    "slam": ("PickToBasketContSlamEnv", "SlamLuncheonMeat"),
}
KEYS = ("head_rgbm", "wrist_rgb", "robot_state", "action")


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_target(item, metadata, instance_id, seed, env_id):
    expected_env, product = PRODUCTS[item]
    if env_id != expected_env or metadata.get("env_id", env_id) != expected_env:
        raise ValueError(f"{item}/{seed}: wrong task")
    if int(metadata["seed"]) != seed or int(metadata["instance_id"]) != instance_id:
        raise ValueError(f"{item}/{seed}: wrong instance or seed")
    actor_product = metadata["target_actor"].split(":", 1)[0].rsplit(".", 1)[-1]
    if actor_product != product:
        raise ValueError(f"{item}/{seed}: wrong target SKU: {actor_product}")
    if metadata["head_camera"] != "left_base_camera_link" or metadata["wrist_camera"] != "fetch_hand":
        raise ValueError(f"{item}/{seed}: wrong cameras")


def check_mask(mask):
    if mask.ndim != 3 or not np.isin(mask, [0, 1]).all():
        raise ValueError("Instance mask must be a binary [T,H,W] array")
    counts = np.count_nonzero(mask, axis=(1, 2))
    if not counts.any():
        raise ValueError("Target mask is empty for the entire episode")
    return counts


def save_preview(head, item, seed, destination):
    import cv2

    frames = []
    for index in np.linspace(0, len(head) - 1, 5, dtype=int):
        rgb = head[index, ..., :3].copy()
        mask = head[index, ..., 3].astype(bool)
        if mask.any():
            rgb[mask] = (0.6 * rgb[mask] + 0.4 * np.array([255, 210, 0])).astype(np.uint8)
            ys, xs = np.where(mask)
            cv2.rectangle(rgb, (int(xs.min()), int(ys.min())),
                          (int(xs.max()), int(ys.max())), (255, 210, 0), 1)
        rgb = cv2.cvtColor(cv2.resize(rgb, (384, 384)), cv2.COLOR_RGB2BGR)
        panel = np.zeros((420, 384, 3), dtype=np.uint8)
        panel[36:] = rgb
        cv2.putText(panel, f"{item} seed {seed} frame {index}", (8, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        frames.append(panel)
    path = destination / f"{item}_{seed}_mask_preview.jpg"
    if not cv2.imwrite(str(path), np.hstack(frames)):
        raise RuntimeError("Could not write preview")


def audit(root, output):
    manifest = validate(root)
    if not manifest["ready"] or manifest["training_trajectories"] != 150:
        raise ValueError("The complete five-item training set is required")
    destination = output.parent
    destination.mkdir(parents=True, exist_ok=True)
    result = {"ready": False, "scope": "all training frames; no labels changed",
              "mask_source": "simulator_target_instance_segmentation_train_only",
              "independent_geometry_check": "existing per-episode replay initial-mask IoU",
              "limitation": "No new per-frame simulator rerender; source masks checked against collection provenance.",
              "training_data_manifest": manifest, "datasets": [], "errors": []}
    total_frames = 0
    try:
        for dataset in manifest["datasets"]:
            item = dataset["item"]
            split = json.loads(Path(dataset["manifest"]).read_text())
            rows = {int(row["seed"]): row for row in split["train"]["episodes"]}
            store = zarr.open_group(dataset["train_zarr"], mode="r")
            attrs = dict(store.attrs)
            if attrs.get("mask_source") != result["mask_source"]:
                raise ValueError(f"{item}: unexpected training mask source")
            if attrs.get("state_action_alignment") != "observation_before_action_t":
                raise ValueError(f"{item}: unexpected frame/action alignment")
            ends = np.asarray(store["meta/episode_ends"][:], dtype=np.int64)
            seeds = attrs["episode_seeds"]
            metadata = attrs["episode_metadata"]
            if len(ends) != len(rows) or len(metadata) != len(rows) or set(seeds) != set(rows):
                raise ValueError(f"{item}: assembled episode metadata differs from split")
            if (np.diff(np.r_[0, ends]) <= 0).any():
                raise ValueError(f"{item}: invalid episode boundaries")
            if any(len(store[f"data/{key}"]) != int(ends[-1]) for key in KEYS):
                raise ValueError(f"{item}: assembled arrays have different lengths")
            record = {"item": item, "zarr": dataset["train_zarr"],
                      "zarr_attributes_sha256": checksum(Path(dataset["train_zarr"]) / ".zattrs"),
                      "episodes": [], "frames": int(ends[-1])}
            result["datasets"].append(record)
            start = 0
            for episode_index, (seed, end, meta) in enumerate(zip(seeds, ends, metadata)):
                seed, end = int(seed), int(end)
                row = rows[seed]
                source = Path(row["npz"])
                replay = json.loads(Path(row["report"]).read_text())
                if (not replay.get("verified") or not replay.get("success")
                        or replay.get("initial_mask_iou", 0) <= 0.9
                        or int(replay["seed"]) != seed):
                    raise ValueError(f"{item}/{seed}: missing independent initial-mask replay verification")
                with np.load(source, allow_pickle=False) as data:
                    env_id = str(data["env_id"]) if "env_id" in data else PRODUCTS[item][0]
                    check_target(item, meta, int(data["instance_id"]), int(data["seed"]), env_id)
                    attempt = row.get("attempt")
                    if attempt is not None and (attempt["target_actor"] != meta["target_actor"]
                                                or int(attempt["instance_id"]) != int(meta["instance_id"])):
                        raise ValueError(f"{item}/{seed}: collection target differs from Zarr target")
                    head = None
                    for key in KEYS:
                        array = data[key]
                        if len(array) != end - start:
                            raise ValueError(f"{item}/{seed}: {key} has wrong frame count")
                        for offset in range(0, len(array), 32):
                            original = array[offset:offset + 32]
                            assembled = store[f"data/{key}"][start + offset:min(end, start + offset + 32)]
                            if not np.array_equal(original, assembled):
                                raise ValueError(f"{item}/{seed}: {key} changed at frame {offset}")
                        if key == "head_rgbm":
                            if array.ndim != 4 or array.shape[-1] != 4:
                                raise ValueError("Head camera must contain RGB and instance mask")
                            head = array
                            counts = check_mask(array[..., 3])
                        elif key in ("robot_state", "action"):
                            if array.shape[1:] != (8,) or not np.isfinite(array).all():
                                raise ValueError(f"{item}/{seed}: invalid 8D {key}")
                    if episode_index in (0, len(seeds) // 2, len(seeds) - 1):
                        save_preview(head, item, seed, destination)
                    record["episodes"].append({
                        "seed": seed, "frames": end - start, "source": str(source),
                        "source_sha256": checksum(source), "target_actor": meta["target_actor"],
                        "instance_id": int(meta["instance_id"]),
                        "initial_replay_mask_iou": replay["initial_mask_iou"],
                        "empty_mask_frames": int(np.sum(counts == 0)),
                        "visible_mask_frames": int(np.sum(counts > 0)),
                        "mask_sha256": hashlib.sha256(head[..., 3].tobytes()).hexdigest(),
                        "all_rgb_mask_joint_action_frames_exact": True})
                start = end
            total_frames += int(ends[-1])
            print(json.dumps({"item": item, "episodes": len(record["episodes"]),
                              "frames": record["frames"], "status": "passed"}), flush=True)
        result.update(ready=True, training_trajectories=150, training_frames=total_frames)
    except Exception as exc:
        result["errors"].append(repr(exc))
        raise
    finally:
        output.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root.resolve(), args.output.resolve())
    print(json.dumps({"ready": report["ready"], "training_frames": report["training_frames"]}), flush=True)
