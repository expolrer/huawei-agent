"""Verify the complete shelf and reconstruct 36 training starts without an arm trajectory."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from dataset_station import CALIBRATION_SHA, CAMERAS, STATION, as_array, capture, dataset_reset
from probe_simulation import gpu_render_cpu_readback, open_scene


SOURCE_SHA = {
    "manifest.json": "b8e0a669482ee8db3d7dd9da2fbabdfde05057f5f70ec552d42484593335c5ae",
    "scene/scene_items.csv": "fac66359f3a116a9ab5e6b627ca9e602a453ab3b54a52fef42db33e4781d61e9",
    "scene/input_config.yaml": "9e829cdcdcd64c402fb5cb6a8c9873e36d2bee4b1f85896eca57f6954326a97c",
}
ARCHIVE_ALIASES = {"CocaColaPETProxy": "cola", "LitEnergyDrinkClassic": "lit"}
PREVIEWS = {"cola", "CherrySodaCan", "lit", "GenericRedWineBottle"}


def checked(path, digest):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"source identity mismatch: {path}")
    return blob


def checked_catalog(assets, calibration):
    shelf = assets / "shelf"
    data = {rel: checked(shelf / rel, sha) for rel, sha in SOURCE_SHA.items()}
    manifest = json.loads(data["manifest.json"])
    inventory = {}
    for row in csv.DictReader(data["scene/scene_items.csv"].decode("utf-8-sig").splitlines()):
        slot = int(row["board_idxs"]) + 1, int(row["col_idxs"]) + 1, int(row["row_idxs"]) + 1
        if slot in inventory:
            raise ValueError(f"duplicate slot in scene CSV: {slot}")
        inventory[slot] = row["actor_name"], row["asset_name"].rsplit(".", 1)[-1]
    slots = {(level, column, row) for level in (2, 3, 4)
             for column in range(1, 13) for row in range(1, 4)}
    placements = {}
    for record in manifest["placement_records"]:
        slot = tuple(record[key] for key in ("level", "column", "row"))
        pair = record["actor"], record["sku"]
        if slot in placements or inventory.get(slot) != pair:
            raise ValueError(f"manifest and CSV disagree on slot {slot}")
        placements[slot] = record
    if set(placements) != slots or set(inventory) != slots or len({a for a, _ in inventory.values()}) != 108:
        raise ValueError("incomplete 3-level, 12-column, 3-row shelf")
    for level, col, _ in slots:
        if len({inventory[level, col, row][1] for row in (1, 2, 3)}) != 1:
            raise ValueError(f"mixed SKUs in lane {level}/{col}")
    archive = json.loads(checked(calibration, CALIBRATION_SHA))
    if archive["shelf_manifest_sha256"] != SOURCE_SHA["manifest.json"]:
        raise ValueError("calibration comes from a different shelf version")
    profiles = archive["profiles"]
    first = [placements[slot] for slot in sorted(slots) if slot[-1] == 1]
    keys = [ARCHIVE_ALIASES.get(record["sku"], record["sku"]) for record in first]
    if len(set(keys)) != 36 or set(keys) != set(profiles):
        raise ValueError("first-item and training station identities do not form a bijection")
    return {name for name, _ in inventory.values()}, list(zip(first, keys)), profiles


def matrix(actor):
    return np.asarray(actor.pose.sp.to_transformation_matrix(), dtype=float)


def camera_stats(obs):
    result = {}
    for label, name in CAMERAS.items():
        stream = obs["sensor_data"][name]
        depth = as_array(stream["depth"]).squeeze()
        rgb = as_array(stream["rgb"]).squeeze()
        valid = np.isfinite(depth) & (depth > 0)
        if depth.ndim != 2 or rgb.shape != (*depth.shape, 3) or valid.sum() < 100 or rgb.std() < .01:
            raise ValueError(f"missing or blank registered RGB-D stream: {name}")
        result[label] = dict(camera=name, valid_depth_pixels=int(valid.sum()), shape=list(depth.shape))
    return result


def settle_station(env, products, shelf, step_count):
    from probe_disturbance import StationHold

    hold = StationHold(env)
    robot_links = {link.name for link in hold.robot.get_links()}
    # Compare articulation and active scene entities, not wheel-floor contacts.
    obstacles = set(products) | {shelf.name}
    obstacles |= {entity.name for actor in (*products.values(), shelf) for entity in actor._objs}
    initial = {name: matrix(actor)[:3, 3] for name, actor in products.items()}
    shift = 0.
    contacts = set()
    for _ in range(step_count):
        hold.step()
        shift = max(shift, max(float(np.linalg.norm(matrix(actor)[:3, 3] - initial[name]))
                               for name, actor in products.items()))
        for contact in env.unwrapped.scene.get_contacts():
            a, b = (getattr(body, "entity", body).name for body in contact.bodies)
            if (a in robot_links and b in obstacles) or (b in robot_links and a in obstacles):
                if max((np.linalg.norm(point.impulse) for point in contact.points), default=0.) > 1e-5:
                    contacts.add(tuple(sorted((a, b))))
        if shift > .005 or contacts:
            break
    return dict(hold.report(), max_stock_motion_m=shift, robot_obstacle_contacts=sorted(contacts),
                passed=shift <= .005 and not contacts and hold.samples == step_count)


def run(assets, calibration, out, backend, settle_steps=0):
    expected, first, profiles = checked_catalog(assets, calibration)
    with gpu_render_cpu_readback(), open_scene(
            assets, None, out, backend, complete_shelf=True) as (env, _):
        base = env.unwrapped
        products = base.actors["products"]
        if set(products) != expected:
            raise ValueError(f"simulator inventory differs: missing {expected - products.keys()}, "
                             f"unexpected {products.keys() - expected}")
        fixture_ids = {(category, str(key)) for category, group in base.actors["fixtures"].items()
                       if isinstance(group, dict) for key in group}
        frozen_poses = {name: matrix(actor) for name, actor in products.items()}
        if any(not np.isfinite(pose).all() for pose in frozen_poses.values()):
            raise ValueError("invalid initial product pose")
        shelf = base.actors["fixtures"]["shelves"][base.active_shelves[0][0]]
        shelf_world = matrix(shelf)
        robot = base.agent.robot
        mount = next(link for link in robot.get_links() if link.name == "torso_lift_link")
        limits = {joint.name: (joint, as_array(joint.get_limits()).copy())
                  for joint in robot.get_active_joints() if joint.name in STATION}
        initial = base.get_state_dict() if settle_steps else None
        rows, errors = [], []
        for record, key in first:
            profile = profiles[key]
            row = {field: record[field] for field in ("level", "column", "sku", "actor")}
            try:
                row["dataset_station"] = dataset_reset(env, profile)
                mount_world = matrix(mount)
                anchor = (np.array(record["collision_min_m"]) + record["collision_max_m"]) / 2
                row["nominal_bbox_center_in_mount_m"] = (
                    np.linalg.solve(mount_world, shelf_world @ np.r_[anchor, 1.])[:3].tolist())
                row["actor_root_in_mount_m"] = np.linalg.solve(
                    mount_world, frozen_poses[record["actor"]])[:3, 3].tolist()
                row["mount_forward_in_shelf"] = np.linalg.solve(shelf_world, mount_world)[:3, 0].tolist()
                if settle_steps:
                    row["physics_hold"] = settle_station(env, products, shelf, settle_steps)
                    if not row["physics_hold"]["passed"]:
                        raise ValueError(f"full shelf hold failed: {row['physics_hold']}")
                obs = base.get_obs()
                row["observations"] = camera_stats(obs)
                if key in PREVIEWS:
                    filename = f"upright_{key}.npz"
                    capture(obs, out / filename)
                    row["rgbd_baseline"] = filename
            except (ValueError, RuntimeError) as exc:
                errors.append(dict(level=row["level"], column=row["column"], error=str(exc)))
            finally:
                for joint, original in limits.values():
                    joint.set_limits(original)
                if settle_steps:
                    base.set_state_dict(initial)
                    if any(not np.allclose(matrix(products[name]), before, atol=2e-6, rtol=0.)
                           for name, before in frozen_poses.items()):
                        raise ValueError("full shelf did not restore the frozen pose between stations")
            rows.append(row)
        if not settle_steps and any(not np.array_equal(matrix(products[name]), before)
                                    for name, before in frozen_poses.items()):
            raise ValueError("station setup moved an object on the shelf")
        if fixture_ids != {(category, str(key)) for category, group in base.actors["fixtures"].items()
                           if isinstance(group, dict) for key in group}:
            raise ValueError("station setup changed fixtures")
        result = dict(scene_source_sha256=SOURCE_SHA, station_source_sha256=CALIBRATION_SHA,
                      loaded_product_actors=len(products), fixture_count=len(fixture_ids),
                      archived_overlay_loaded=False, requested_hold_steps_per_station=settle_steps,
                      commanded_arm_paths=0,
                      verified_stations=len(rows) - len(errors), stations=rows, errors=errors)
        (out / "full_shelf_station_readback.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "stations"}), flush=True)
        return not errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--backend", default="cuda:0", choices=("cpu", "cuda:0", "cuda:1"))
    parser.add_argument("--settle-steps", type=int, choices=(0, 20, 60), default=0)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.assets.resolve(strict=True), args.calibration.resolve(strict=True),
                               args.out.resolve(), args.backend, args.settle_steps) else 1)
