"""Compare depth fits on saved sensor frames without starting simulation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bottle_body_pilot29 import tilted_in_front_lane
from full_shelf_contact_bump96 import detect_grasp_target
from payload_geometry import visual_matrix
from radial_pose import RadialProfile


def frame(path, shelf_from_world):
    result = {}
    with np.load(path, allow_pickle=False) as record:
        for camera in ("head", "wrist", "right_head"):
            k = np.array(record[f"{camera}_intrinsic_cv"], dtype=float)
            k[:2, 2] -= .5
            result[camera] = (record[f"{camera}_depth_m"], record[f"{camera}_rgb"], k,
                              shelf_from_world @ record[f"{camera}_world_from_camera_cv"])
    return result


def check_frame(before, after, nominal, search, model, dense):
    result, rays, _ = detect_grasp_target(before, after, nominal, search, model,
                                         connected_depth_refit=True, dense_front_refit=dense)
    fit = result.get("catalog_pose")
    admitted, tilt = tilted_in_front_lane(visual_matrix(fit), nominal, nominal[1, 1] - nominal[0, 1]) if fit else (False, None)
    return dict(admitted=bool(admitted), tilt_deg=tilt, rays=len(rays), observation=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.report.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.sha256:
        parser.error("archived RGB-D trial report changed")
    item = json.loads(raw)
    trial, = item["trials"]
    if trial["case"] != "SpringWater" or trial["slot"] != [2, 5, 1]:
        parser.error("not the reviewed spring-water trial")
    directory = args.report.parent / f"SpringWater_{trial['impulse']}"
    transform = np.asarray(trial["shelf_from_world"])
    nominal = np.asarray(trial["nominal_box_shelf_m"])
    search = np.asarray(trial["search_box_shelf_m"])
    model = RadialProfile.from_glb(Path(item["catalog_source"]["path"]))
    baseline = frame(directory / "upright.npz", transform)
    results = []
    for tick in (5, 10, 20, 40, 60, 80):
        path = directory / f"disturbed_{tick:03}.npz"
        obs = frame(path, transform)
        results.append(dict(tick=tick, frame_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            difference_only=check_frame(baseline, obs, nominal, search, model, False),
                            dense_front=check_frame(baseline, obs, nominal, search, model, True)))
    args.out.write_text(json.dumps(dict(source_sha256=args.sha256, sensor_only=True, rows=results),
                                   allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
