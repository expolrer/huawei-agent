"""Plan offline from two calibrated depth observations; output only JSON."""

import argparse
import json
from pathlib import Path

import numpy as np

from recovery import Rejected, foreground, isolate, plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", required=True, help="Exact archived case or SKU key")
    p.add_argument("--observation", type=Path, required=True)
    p.add_argument("--jaw-m", type=float, required=True)
    p.add_argument("--withdraw-m", type=float, required=True)
    p.add_argument("--calibration", type=Path, default=Path(__file__).with_name("shelf_calibration.json"))
    args = p.parse_args()
    profiles = json.loads(args.calibration.read_text())["profiles"]
    if args.case not in profiles:
        raise Rejected("no dataset-backed start or placement range for this case")
    with np.load(args.observation, allow_pickle=False) as frames:
        roi = frames["roi"]
        observations = []
        for instant in ("before", "after"):
            views = []
            for camera in ("head", "wrist"):
                key = f"{instant}_{camera}_"
                views.append(foreground(frames[key+"depth_m"], frames[key+"empty_m"],
                                        frames[key+"K"], frames[key+"slot_from_camera"], roi))
            if min(map(len, views)) < 12:
                raise Rejected("both depth views must support the target")
            observations.append(isolate(np.concatenate(views)))
        prior = observations[0]
        center = (prior.min(0)+prior.max(0))/2
        # Always return to the verified pre-contact occupancy. No wider 3D
        # generalization envelope is inferred from the campaign's lateral offsets.
        bounds = [center,center]
        pose = plan(prior, observations[1], bounds, args.jaw_m, args.withdraw_m,
                    frames["top_pair"] if "top_pair" in frames else None)
    out = dict(case=args.case, mode="plan_only", status=pose["status"], fit=pose["fit"],
               required_initial_state=profiles[args.case])
    if pose["status"] == "planned":
        out.update(requires_simulator_ik_collision_and_release_verification=True,
                   target_center_m=pose["home_center"].tolist(),
                   waypoints=[dict(stage=s, xyz_m=x.tolist(), rotation=r.tolist())
                              for s,x,r in pose["waypoints"]])
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
