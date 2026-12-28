"""Replay training preparation only; keep GT labels separate from observable inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import uuid

import cv2
import numpy as np


VERSION = "initial_approached_grounding_v1"
# Same task/product mapping as audit_training_masks.PRODUCTS.
PRODUCTS = {
    "fanta": ("PickToBasketContFantaEnv", "FantaSaborNaranja2L"),
    "nivea": ("PickToBasketContNiveaEnv", "NiveaBodyMilk"),
    "stars": ("PickToBasketContStarsEnv", "NestleHoneyStars"),
    "nestle": ("PickToBasketContNestleEnv", "NestleFitnessChocolateCereals"),
    "slam": ("PickToBasketContSlamEnv", "SlamLuncheonMeat"),
}
HEAD_SIZE, WRIST_SIZE = 1024, 128
MIN_VISIBLE, MIN_MARGIN = 8, 2.0


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_png(path, array, rgb=False):
    path = Path(path)
    temporary = path.with_name(path.stem + "." + uuid.uuid4().hex + ".tmp.png")
    try:
        image = cv2.cvtColor(array, cv2.COLOR_RGB2BGR) if rgb else array
        if not cv2.imwrite(str(temporary), image):
            raise IOError("PNG write failed: " + str(path))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def actor_product(name):
    return str(name).split(":", 1)[0].rsplit(".", 1)[-1]


def mask_label(mask):
    """GT-only visible half-open box and an interior pixel-center, both normalized."""
    mask = np.asarray(mask, dtype=np.uint8)
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None, None
    height, width = mask.shape
    box = np.asarray([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float)
    # Padding also makes a full-image foreground mask have a well-defined interior.
    distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    y, x = np.unravel_index(int(distance.argmax()), distance.shape)
    return (box * 1000 / [width, height, width, height]).tolist(), [
        (float(x) + 0.5) * 1000 / width, (float(y) + 0.5) * 1000 / height,
    ]


def candidate_audit(segmentation, actors, designated, gripper_pixel):
    """GT diagnostics only: distance to visible support, not distance to its box."""
    point = np.asarray(gripper_pixel, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError("A finite FK-derived gripper pixel is required")
    rows = []
    for name, instance_id in sorted(actors.items()):
        mask = np.asarray(segmentation) == instance_id
        ys, xs = np.nonzero(mask)
        height, width = mask.shape
        box = ((np.asarray([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float)
                * 1000 / [width, height, width, height]).tolist() if len(xs) else None)
        distance = float(np.hypot(xs - point[0], ys - point[1]).min()) if len(xs) else None
        rows.append(dict(actor=name, instance_id=int(instance_id), designated=name == designated,
                         visible_pixels=len(xs), bbox_2d=box, gripper_distance_px=distance))
    return rows


def grounding_eligibility(candidates, designated, min_visible=MIN_VISIBLE, min_margin=MIN_MARGIN):
    targets = [row for row in candidates if row["actor"] == designated]
    if len(targets) != 1:
        raise ValueError("Designated actor missing or duplicated in candidate audit")
    target = targets[0]
    visible = sorted((row for row in candidates if row["visible_pixels"] > 0),
                     key=lambda row: (row["gripper_distance_px"], row["actor"]))
    nearest = visible[0]["actor"] if visible else None
    others = [row["gripper_distance_px"] for row in visible if row["actor"] != designated]
    margin = (min(others) - target["gripper_distance_px"]
              if others and target["gripper_distance_px"] is not None else None)
    details = dict(nearest_actor=nearest, designated_margin_px=margin,
                   minimum_visible_pixels=min_visible, minimum_margin_px=min_margin,
                   criterion="GT audit proxy, not proof of observable identity")
    if target["visible_pixels"] < min_visible:
        return False, "invisible" if target["visible_pixels"] == 0 else "insufficient_visible_support", details
    if nearest != designated and margin is not None and margin < 0:
        return False, "conflicting_nearest", details
    if margin is not None and margin < min_margin:
        return False, "ambiguous_margin", details
    return True, "eligible", details


def assistant_label(sample):
    # Ineligible targets remain in audits but must not become forced positive labels.
    return dict(visible=sample["eligible"],
                bbox_2d=sample["bbox_2d"] if sample["eligible"] else None,
                point_2d=sample["point_2d"] if sample["eligible"] else None)


def project_gripper(extrinsic, intrinsic, tcp_position, shape):
    point = np.asarray(extrinsic, dtype=float)[:3, :3] @ np.asarray(tcp_position, dtype=float)
    point += np.asarray(extrinsic, dtype=float)[:3, 3]
    pixel = np.asarray(intrinsic, dtype=float) @ point
    if not np.isfinite(pixel).all() or point[2] <= 0 or pixel[2] <= 0:
        raise ValueError("Invalid calibrated gripper projection")
    xy = pixel[:2] / pixel[2]
    height, width = shape
    return xy.tolist(), (xy * 1000 / [width, height]).tolist()


def resolve_path(value, parent):
    path = Path(value)
    return (path if path.is_absolute() else parent / path).resolve()


def resolve_project_root():
    configured = os.environ.get("FETCH_PROJECT_ROOT")
    if configured:
        root = Path(configured).expanduser().resolve()
        if not (root / "collect_fixed_arm.py").is_file():
            raise ValueError("FETCH_PROJECT_ROOT must contain collect_fixed_arm.py: " + str(root))
        return root
    candidates = list(Path(__file__).resolve().parents)
    candidates.extend(Path(entry).resolve() for entry in sys.path if entry)
    for root in candidates:
        if (root / "collect_fixed_arm.py").is_file():
            return root
    raise ValueError("Cannot locate collect_fixed_arm.py; set FETCH_PROJECT_ROOT")


def load_manifest(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("official_validation_used") is not False:
        raise ValueError("Require an explicitly training-only prepared manifest")
    episodes = manifest["episodes"]
    if len(episodes) != 150 or len({row["id"] for row in episodes}) != 150:
        raise ValueError("Expected exactly 150 unique prepared training episodes")
    for item in PRODUCTS:
        rows = [row for row in episodes if row["item"] == item]
        if len(rows) != (50 if item == "fanta" else 25):
            raise ValueError("Unexpected training pool count: " + item)
        if len({int(row["seed"]) for row in rows}) != len(rows):
            raise ValueError("Duplicate training seed: " + item)
        if {row["split"] for row in rows} != {"train", "dev"}:
            raise ValueError("Require prepared train/dev assignments for " + item)
    for row in episodes:
        if row["split"] not in ("train", "dev") or not re.fullmatch(r"[A-Za-z0-9_-]+", row["id"]):
            raise ValueError("Invalid prepared episode identity/split")
        for key in ("source", "frames_dir", "masks_dir"):
            row[key] = str(resolve_path(row[key], path.parent))
        if not Path(row["source"]).is_file() or digest(row["source"]) != row["source_sha256"]:
            raise ValueError("Missing or changed prepared source: " + row["id"])
    return sorted(episodes, key=lambda row: row["id"])


def build_reference(episode, output):
    """Use one TRAIN trajectory's sampled exported RGB256 crops, without mask paint."""
    if episode["split"] != "train":
        raise ValueError("Development episodes cannot provide catalog references")
    sampled = np.unique(np.linspace(0, int(episode["frame_count"]) - 1,
                                    min(32, int(episode["frame_count"])), dtype=int))
    choices = []
    for index in sampled:
        image = Path(episode["frames_dir"]) / f"{index:06d}.png"
        mask = Path(episode["masks_dir"]) / image.name
        rgb = cv2.imread(str(image), cv2.IMREAD_COLOR)
        support = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
        if rgb is None or rgb.shape != (256, 256, 3) or support is None or support.shape != (256, 256):
            raise ValueError("Missing or non-Head256 exported reference frame")
        if not np.isin(support, [0, 255]).all():
            raise ValueError("Invalid exported reference mask")
        choices.append((int(np.count_nonzero(support)), int(index), image, mask))
    if not choices or max(row[0] for row in choices) < MIN_VISIBLE:
        raise ValueError("No visible sampled reference in " + episode["id"])
    _, index, image_path, mask_path = max(choices, key=lambda row: (row[0], -row[1]))
    provenance = dict(version=VERSION, episode_id=episode["id"], split="train", frame=index,
                      source_sha256=digest(episode["source"]),
                      sampled_files=[dict(frame=t, image_sha256=digest(im), mask_sha256=digest(ma))
                                     for _, t, im, ma in choices])
    source_fingerprint = fingerprint(provenance)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    image_out = output / (episode["item"] + ".png")
    metadata = output / (episode["item"] + ".json")
    if metadata.exists():
        try:
            prior = json.loads(metadata.read_text(encoding="utf-8"))
            if (prior["source_fingerprint"] == source_fingerprint and image_out.is_file()
                    and digest(image_out) == prior["image_sha256"]):
                return prior
        except (ValueError, KeyError, TypeError):
            pass
    rgb = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    ys, xs = np.nonzero(mask)
    save_png(image_out, rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    record = dict(provenance, image=str(image_out.resolve()), source_fingerprint=source_fingerprint,
                  image_sha256=digest(image_out), mask_painted=False)
    atomic_json(metadata, record)
    return record


def replay_spec(episode):
    attempt = episode.get("collection_entry", {}).get("attempt") or {}
    rbm = Path(os.environ.get("ROBOBENCHMART_ROOT", Path.home() / "robot/RoboBenchMart"))
    # The independent replay audit uses this scene for legacy Fanta collections.
    default_scene = episode.get("default_scene") or str(rbm / "demo_envs/pick_to_basket")
    with np.load(episode["source"], allow_pickle=False) as data:
        env_id = str(data["env_id"]) if "env_id" in data else attempt.get("env_id") or PRODUCTS[episode["item"]][0]
        scene = str(data["scene_dir"]) if "scene_dir" in data else attempt.get("scene_dir") or default_scene
        target = str(data["target_actor"]) if "target_actor" in data else attempt.get("target_actor")
        setup = np.asarray(data["setup_actions"])
        initial_state = np.asarray(data["robot_state"][0], dtype=float)
    if not env_id or not scene or not target:
        raise ValueError("Missing environment, scene or designated actor: " + episode["id"])
    if env_id != PRODUCTS[episode["item"]][0] or actor_product(target) != PRODUCTS[episode["item"]][1]:
        raise ValueError("Environment or designated actor does not match the requested SKU")
    if attempt.get("target_actor") and attempt["target_actor"] != target:
        raise ValueError("NPZ and collection attempt disagree on designated target")
    scene = Path(scene).resolve()
    if not scene.is_dir():
        raise ValueError("Missing replay scene: " + str(scene))
    if setup.size and (setup.ndim != 2 or setup.shape[1] != 13 or not np.isfinite(setup).all()):
        raise ValueError("Invalid recorded Fetch setup actions")
    if initial_state.shape != (8,) or not np.isfinite(initial_state).all():
        raise ValueError("Invalid initial arm/gripper state")
    return env_id, scene, target, setup, initial_state


def source_fingerprint(episode, reference, gpu):
    return fingerprint(dict(version=VERSION, renderer_sha256=digest(__file__), episode=episode,
                            source_sha256=digest(episode["source"]), reference=reference,
                            render_gpu=gpu, head_size=HEAD_SIZE, wrist_size=WRIST_SIZE,
                            minimum_visible=MIN_VISIBLE, minimum_margin=MIN_MARGIN))


def load_complete(path, expected_fingerprint):
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        required = ("id", "item", "product", "split", "image", "wrist_image", "mask", "reference",
                    "gripper_xy1000", "bbox_2d", "point_2d", "eligible", "reason", "all_candidate_audit")
        if (record.get("status") != "complete" or record.get("source_fingerprint") != expected_fingerprint
                or not all(key in record for key in required) or type(record["eligible"]) is not bool):
            return None
        if record["assistant_label"] != assistant_label(record):
            return None
        for key, shape in (("image", (HEAD_SIZE, HEAD_SIZE, 3)),
                           ("wrist_image", (WRIST_SIZE, WRIST_SIZE, 3)), ("mask", (HEAD_SIZE, HEAD_SIZE))):
            image_path = Path(record[key])
            if not image_path.is_file() or digest(image_path) != record["artifact_sha256"][key]:
                return None
            array = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if array is None or array.shape != shape or array.dtype != np.uint8:
                return None
            if key == "mask" and not np.isin(array, [0, 255]).all():
                return None
        if digest(record["reference"]) != record["artifact_sha256"]["reference"]:
            return None
        return record
    except (OSError, ValueError, KeyError, TypeError):
        return None


def render_episode(episode, reference, output, gpu, expected_fingerprint, replay=None):
    # Simulator imports are deliberately delayed so pure contract tests never start it.
    import gymnasium as gym
    from collect_fixed_arm import (HEAD_CAMERA, WRIST_CAMERA, arm_joint_names, arm_state,
                                  as_numpy, get_tcp_pose)

    env_id, scene, target, setup, initial_state = replay if replay is not None else replay_spec(episode)
    env = gym.make(env_id, robot_uids="ds_fetch_basket", config_dir_path=str(scene), num_envs=1,
                   control_mode="pd_joint_pos", sim_backend="cpu", render_backend=f"cuda:{gpu}",
                   render_mode="rgb_array", obs_mode="rgb+segmentation", parallel_in_single_scene=False,
                   sensor_configs={HEAD_CAMERA: {"width": HEAD_SIZE, "height": HEAD_SIZE},
                                   WRIST_CAMERA: {"width": WRIST_SIZE, "height": WRIST_SIZE}})
    try:
        env.reset(seed=int(episode["seed"]), options={"reconfigure": True})
        for command in setup:
            env.step(command)
        base = env.unwrapped
        if target not in base.actors["products"]:
            raise ValueError("Designated actor missing from replay scene: " + target)
        state_error = float(np.max(np.abs(arm_state(base, arm_joint_names(base)) - initial_state)))
        if state_error > 0.03:
            raise ValueError(f"Initial approached replay state mismatch: {state_error}")
        obs = base.get_obs()
        sensor = obs["sensor_data"]
        head = as_numpy(sensor[HEAD_CAMERA]["rgb"])[0]
        wrist = as_numpy(sensor[WRIST_CAMERA]["rgb"])[0]
        segmentation = as_numpy(sensor[HEAD_CAMERA]["segmentation"])[0, :, :, 0]
        if (head.shape != (HEAD_SIZE, HEAD_SIZE, 3) or wrist.shape != (WRIST_SIZE, WRIST_SIZE, 3)
                or head.dtype != np.uint8 or wrist.dtype != np.uint8
                or segmentation.shape != head.shape[:2]):
            raise ValueError("Replay camera shape/dtype differs from the requested unmodified RGB")
        parameters = obs["sensor_param"][HEAD_CAMERA]
        gripper_pixel, gripper_xy1000 = project_gripper(
            as_numpy(parameters["extrinsic_cv"])[0], as_numpy(parameters["intrinsic_cv"])[0],
            get_tcp_pose(base).p, head.shape[:2])
        actors = {name: int(as_numpy(actor.per_scene_id).reshape(-1)[0])
                  for name, actor in base.actors["products"].items()
                  if actor_product(name) == PRODUCTS[episode["item"]][1]}
        candidates = candidate_audit(segmentation, actors, target, gripper_pixel)
        eligible, reason, ambiguity = grounding_eligibility(candidates, target)
        mask = (segmentation == actors[target]).astype(np.uint8)
        box, point = mask_label(mask)
        folder = Path(output) / "episodes" / episode["id"]
        folder.mkdir(parents=True, exist_ok=True)
        files = dict(image=folder / "initial_rgb.png", wrist_image=folder / "initial_wrist.png",
                     mask=folder / "initial_visible_mask.png", reference=Path(reference["image"]))
        save_png(files["image"], head, rgb=True)
        save_png(files["wrist_image"], wrist, rgb=True)
        save_png(files["mask"], mask * 255)
        sample = dict(id=episode["id"], item=episode["item"], product=episode["product"], split=episode["split"],
                      **{key: str(path.resolve()) for key, path in files.items()},
                      gripper_xy1000=gripper_xy1000, bbox_2d=box, point_2d=point,
                      eligible=eligible, reason=reason, all_candidate_audit=candidates,
                      ambiguity_audit=ambiguity, gripper_pixel=gripper_pixel,
                      source=episode["source"], source_sha256=episode["source_sha256"],
                      source_fingerprint=expected_fingerprint, status="complete", version=VERSION,
                      state_max_abs_error=state_error, env_id=env_id, scene_dir=str(scene),
                      setup_steps=len(setup), model_inference_used=False, official_validation_used=False,
                      observable_input_keys=["product", "image", "reference", "gripper_xy1000"],
                      supervision_only_keys=["bbox_2d", "point_2d", "mask", "all_candidate_audit",
                                             "ambiguity_audit", "eligible", "reason"],
                      artifact_sha256={key: digest(path) for key, path in files.items()})
        sample["assistant_label"] = assistant_label(sample)
        return sample
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.gpu < 0 or args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("Require gpu >= 0 and 0 <= shard < shards")
    episodes = load_manifest(args.manifest)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    tasks = episodes[args.shard::args.shards]
    suffix = "" if args.shards == 1 else f".shard{args.shard}of{args.shards}"
    status_path = output / f"render_initial{suffix}_status.json"
    manifest_path = output / f"grounding_manifest{suffix}.json"
    summary = dict(version=VERSION, shard=args.shard, shards=args.shards, expected=len(tasks),
                   source_manifest=str(args.manifest.resolve()), source_manifest_sha256=digest(args.manifest),
                   official_validation_used=False, samples=[])
    records = summary["samples"]

    def checkpoint(status, **extra):
        atomic_json(manifest_path, dict(summary, status=status, completed=len(records)))
        atomic_json(status_path, dict(status=status, shard=args.shard, shards=args.shards,
                    completed=len(records), expected=len(tasks), eligible=sum(row["eligible"] for row in records),
                    ineligible=sum(not row["eligible"] for row in records), **extra))

    checkpoint("running")
    try:
        references = {item: build_reference(next(row for row in episodes
                      if row["item"] == item and row["split"] == "train"), output / "references") for item in PRODUCTS}
        # Match the existing replay tools' import/configuration environment, never evaluation launchers.
        root = resolve_project_root()
        rbm = Path(os.environ.get("ROBOBENCHMART_ROOT", Path.home() / "robot/RoboBenchMart")).resolve()
        sys.path.insert(0, str(root))
        sys.path.insert(0, str(rbm))
        # Resolve scenes before changing cwd; source paths were resolved by load_manifest.
        for episode in tasks:
            replay = replay_spec(episode)
            _, scene, _, _, _ = replay
            episode = dict(episode, default_scene=str(scene))
            reference = references[episode["item"]]
            expected = source_fingerprint(episode, reference, args.gpu)
            record_path = output / "episodes" / episode["id"] / "initial.json"
            sample = load_complete(record_path, expected)
            if sample is None:
                if not rbm.is_dir():
                    raise ValueError("Missing RoboBenchMart checkout: " + str(rbm))
                previous_cwd = Path.cwd()
                try:
                    os.chdir(rbm)
                    sample = render_episode(episode, reference, output, args.gpu, expected, replay=replay)
                finally:
                    os.chdir(previous_cwd)
                atomic_json(record_path, sample)
                if load_complete(record_path, expected) is None:
                    raise ValueError("Rendered artifacts failed completion validation: " + episode["id"])
            records.append(sample)
            checkpoint("running")
            print(json.dumps(dict(id=sample["id"], eligible=sample["eligible"], reason=sample["reason"])), flush=True)
        checkpoint("complete")
    except Exception as exc:
        checkpoint("error", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
