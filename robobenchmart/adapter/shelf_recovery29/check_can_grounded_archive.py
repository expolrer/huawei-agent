"""Read-only visual regression on centerDeck96. Pass the recovery and GLB paths."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

from can_axis_sequence import grounded_can_witness
from full_shelf_temporal_track import ring_profile
from recovery import Rejected
from short_bottle_upright_audit import read_views


def replay(root, asset):
    blob = (root / "full_shelf_visual_readback.json").read_bytes()
    if hashlib.sha256(blob).hexdigest() != "2f461b9522f5c0754d6c0ed6c15c29a992c6eba550ab44892ba99028bdb3a976":
        raise ValueError("wrong contact archive")
    trial, = json.loads(blob)["trials"]
    frame = np.asarray(trial["shelf_from_world"])
    nominal = np.asarray(trial["nominal_box_shelf_m"])
    record = trial["active_view"]["physical"]
    fit = record["descent"]["supported_fit"]
    old = read_views(next(root.glob("*/recipe_level.npz")), frame)
    views = read_views(next(root.glob("*/recipe_lower.npz")), frame)
    estimate = views["wrist"][3] @ np.linalg.solve(
        old["wrist"][3], np.asarray(record["level"]["landing_fit"]["pose"]))
    cx = nominal[:, 0].mean()
    bounds = [[cx-.002, cx+.002], record["coffee_home_reference"]["depth_span_m"]]
    # Offline visual controls only; live release separately requires the recooked hull.
    mesh = trimesh.load(asset, force="scene").to_mesh()
    profile = ring_profile(mesh.vertices)

    def check(cameras, pose):
        return grounded_can_witness(cameras, fit, pose, record["return_preview"],
                                    profile, mesh, nominal[0, 2]+.004, bounds)

    print(check(views, estimate)["level"]["hits"])
    for case in (-6, -1, 1, 6, "missing", "duplicate", "head", "right_head", "slot"):
        cameras = views.copy()
        t = estimate.copy()
        if case == "missing":
            del cameras["head"]
        elif case == "duplicate":
            cameras["head"] = cameras["right_head"]
        elif case in ("head", "right_head"):
            z, *rest = cameras[case]
            cameras[case] = (z+.006, *rest)
        elif case == "slot":
            t[1, 3] += .0003
        else:
            t[2, 3] += case*.001
        try:
            check(cameras, t)
        except Rejected as exc:
            print(case, str(exc))
        else:
            raise AssertionError(case)


if __name__ == "__main__":
    replay(Path(sys.argv[1]), Path(sys.argv[2]))
