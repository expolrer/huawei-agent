"""Run read-only on 32; export provenance and station starts, not online observations."""

import collections
import hashlib
import json
from pathlib import Path


base = Path("/work/storage/depth/front_train_5x50_7qg2xvay")
verified_root = Path("/work/storage/depth/front_stop_batch50_QP2xO1")
scene = Path("/work/robot/robobenchmart-dexgraspvla/data/assorted_beverage_shelf_v4_179rht7v/manifest.json")


def verified(path, digest):
    path = path.resolve(strict=True)
    if not path.is_relative_to(verified_root):
        raise ValueError("not a reviewed result path")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("archive digest mismatch: " + str(path))
    return json.loads(data)


def main():
    manifest = json.loads(scene.read_text())
    source = base / "all36.json"
    archive = json.loads(source.read_text())
    cases = collections.defaultdict(list)
    for row in archive["episodes"]:
        cases[row["case"]].append(row)
    if len(cases) != 36:
        raise ValueError("wrong shelf cohort")
    profiles = {}
    for key, rows in sorted(cases.items()):
        nominal = min(rows,key=lambda row:(abs(row["offset_m"]),row["trial"]))
        path=Path(nominal["result"])
        result=verified(path,nominal["result_sha256"])
        if (not result["front_stop_only"] or len(result["picks"])!=1 or
                not result["picks"][0]["held_clear"] or
                result["fixed_station"]["per_step_teleport"]):
            raise ValueError("wrong archived station semantics")
        trace=verified(path.parent/result["picks"][0]["trace_file"],nominal["trace_sha256"])
        first=trace[0]
        if first["phase"]!=0 or first["contacts"] or first["event"]["held"]:
            raise ValueError("unverified initial frame")
        low,high=min(x["offset_m"] for x in rows),max(x["offset_m"] for x in rows)
        profiles[key]=dict(
            approved_trials=len(rows), observed_campaign_lateral_offset_m=[low,high],
            trial=nominal["trial"], result_sha256=nominal["result_sha256"],
            trace_sha256=nominal["trace_sha256"],
            dataset_station_pose_joint_targets=result["fixed_station"]["target"],
            base_world_xyz=first["base_xyz"], base_world_quaternion_wxyz=first["base_quat"],
            lift_m=first["lift_m"], arm_rad=first["command_arm"], measured_arm_rad=first["measured_arm"],
            measured_jaw_m=first["measured_gripper"],
            fixture=result["feed_hardware"])
    print(json.dumps(dict(shelf_manifest_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
        source_campaign_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), source_campaign=str(source),
        scene=manifest, profiles=profiles, training_envelope_note=(
        "Campaign offset is a lateral input, not a box of allowed 3D positions. "
        "Return to the last verified upright depth observation; no extrapolation in depth or height.")),
        ensure_ascii=True))


if __name__ == "__main__":
    main()
