"""Read-only contact comparison: geometry run followed by archived vision runs."""

import sys, glob, json, numpy as np
from scipy.spatial.transform import Rotation
import xml.etree.ElementTree as ET

if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1])
from stock_contact_audit import pad_first_touch
from pathlib import Path
from scipy.optimize import least_squares
from fallen_transfer import read_views, supported_estimate
from radial_pose import RadialProfile, upright_to


def fit5(path, t):
    name = t["case"]
    base = Path(path) / "vision"
    src = base / (name + "_tip")
    model = RadialProfile.from_glb(base / "scene" / "bottles" / (name + ".glb"))

    def read(n):
        return read_views(src / (n + ".npz"), np.asarray(t["shelf_from_world"]))

    init, pts = supported_estimate(
        read("upright"),
        [read("early_%03d" % i) for i in range(1, 5)] + [read("disturbed_005")],
        read("disturbed_100"),
        np.array(t["nominal_box_shelf_m"]),
        model,
        with_points=True,
    )
    p = np.array(init["origin_m"])
    u = np.array(init["axis"])

    def decode(x):
        axis = Rotation.from_rotvec(np.cross(u, [0, 0, 1]) * x[4] + [0, 0, x[3]]).apply(
            u
        )
        return p + x[:3], axis

    def residual(x):
        center, axis = decode(x)
        points = pts - center
        a = points @ axis
        r = np.linalg.norm(points - a[:, None] * axis, axis=1)
        return model.residual(np.column_stack((a, r)))

    limit = np.array([0.003, 0.003, 0.002, 0.03, 0.03])
    sol = least_squares(
        residual, np.zeros(5), loss="cauchy", f_scale=0.0008, bounds=(-limit, limit)
    )
    center, axis = decode(sol.x)
    out = np.eye(4)
    out[:3, :3] = upright_to(axis)
    out[:3, 3] = center
    print("refine", name, np.round(sol.x * 1000, 4), len(pts))
    return out


if __name__ == "__main__":
    ref = sys.argv[1]
    for path in sys.argv[2:]:
        (file,) = glob.glob(path + "/vision/*_tip/dry_grasp.json")
        s = json.load(open(file))
        t = json.load(open(path + "/vision/full_shelf_visual_readback.json"))["trials"][
            0
        ]
        name = t["case"]
        plan = s["checked_recipe"]
        r = s["candidates"][plan["candidate_index"]]
        d = json.load(open(ref + "/vision/" + name + "_tip/posthoc_geometry.json"))
        truth = np.asarray(d["poses"][d["target"]])
        predicted = np.asarray(plan["visual_pose_shelf"])
        palm = np.array(
            r["shelf_arm_frames"]["entered_frames"]["gripper_link"]["shelf_from_frame"]
        )
        print(
            name,
            "replay mm",
            1000
            * np.linalg.norm(truth[:3, 3] - t["samples"][-1]["target_root_shelf_m"]),
            "tilt",
            np.degrees(np.arccos(truth[2, 2])) - t["samples"][-1]["tilt_deg"],
        )
        print(
            "err xyz",
            1000 * (truth - predicted)[:3, 3],
            "axis err",
            np.degrees(np.arccos(np.clip(truth[:3, 2] @ predicted[:3, 2], -1, 1))),
        )
        robot = ET.parse(path + "/vision/fetch_basket_lift800.urdf")
        refined = fit5(path, t)
        for turn in ("original", "refined"):
            print(turn)
            target = truth
            if turn == "refined":
                palm = refined @ np.linalg.solve(predicted, palm)
            tool = np.linalg.solve(target, palm)
            offsets = []
            for side, opening in zip(
                ("l", "r"), r["carry_preview"]["start_closed_jaws_m"]
            ):
                joint = robot.find("joint[@name='" + side + "_gripper_finger_joint']")
                axis = tool[:3, :3] @ np.fromstring(
                    joint.find("axis").get("xyz"), sep=" "
                )
                pos = (
                    tool[:3, 3]
                    + tool[:3, :3]
                    @ np.fromstring(joint.find("origin").get("xyz"), sep=" ")
                    + opening * axis
                )
                pad = (
                    np.array(d["hand"][side + "_gripper_finger_link"][0])
                    @ tool[:3, :3].T
                    + pos
                )
                offsets.append(1000 * pad_first_touch(d["parts"], pad, axis))
            print(
                "offsets",
                np.round(offsets, 4),
                "skew",
                round(offsets[1] - offsets[0], 4),
            )

            from visual_closure import EncoderLimitedClose

            end = np.asarray(r["carry_preview"]["start_closed_jaws_m"])
            contacts = end + np.array(offsets) * 0.001
            pads = [item["jaws_m"] for item in r["bilateral_checks"]]
            start = end.min() + 0.005
            print("sim contacts mm", contacts * 1000, "pads", np.max(pads) * 1000)
            # A stationary product and ideal symmetric motor isolate contact timing.
            fixed = contacts
            try:
                enc = EncoderLimitedClose((start - 0.02) / 0.03, pads, 0.05)
                for tick in range(240):
                    measured = np.maximum(fixed, enc.position_m)
                    action, latched = enc.advance(measured)
                    if latched:
                        print("latched", tick, enc.position_m * 1000)
                        break
                else:
                    print("no latch")
            except ValueError as exc:
                print(str(exc))
