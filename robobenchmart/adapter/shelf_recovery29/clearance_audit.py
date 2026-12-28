"""Compare collision geometry at observed and oracle poses without moving the arm."""

from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from pregrasp_check import load_planner
from payload_geometry import PayloadScene, support_only, visual_matrix


def scene_geometry(env, target, frame, frozen_file):
    from dsynth.planning.utils import get_fcl_object_name

    planner = load_planner(env, frozen_file)
    return PayloadScene(planner.planner.planning_world, planner, frame, get_fcl_object_name(target))


def lane_transfer_screen(scene, pose, model):
    """Check the nominal payload only: fixed x, along lane, up, then out."""
    initial = scene.contacts(pose)
    report = dict(initial_collisions=initial, sample_spacing_m=.001,
                  robot_path_checked=False, grasp_checked=False, motion_authorized=False, trials=[])
    if not support_only(initial):
        return dict(report, status="initial_target_collision_unresolved")

    surface = model.support_points() @ pose[:3, :3].T + pose[:3, 3]
    y_max = float(surface[:, 1].max())
    initial_support = {c["obstacle"]: c["depth_m"] for c in initial}
    admitted = False
    for shift in (-.003, -.006, -.010, .003, .006, .010):
        for lift in (.030, .050, .070, .090):
            withdraw = max(.120, y_max + shift + .025)
            row = dict(shift_along_lane_m=shift, lift_m=lift, withdraw_m=withdraw)
            report["trials"].append(row)
            if withdraw > .30:
                row.update(status="rejected", phase="withdraw", detail="travel_limit")
                break
            start = np.zeros(3)
            limits = initial_support.copy()
            ends = (("shift", np.array([0., shift, 0.])),
                    ("lift", np.array([0., shift, lift])),
                    ("withdraw", np.array([0., shift - withdraw, lift])))
            for phase, end in ends:
                count = int(np.ceil(np.linalg.norm(end - start) / report["sample_spacing_m"]))
                for i in range(1, count + 1):
                    offset = start + (end - start) * (i / count)
                    current = pose.copy()
                    current[:3, 3] += offset
                    contacts = scene.contacts(current)
                    require_clear = phase == "withdraw" or (phase == "lift" and i == count)
                    forbidden = [c for c in contacts if require_clear or c["depth_m"] is None
                                 or c["obstacle"] not in limits or c["depth_m"] > limits[c["obstacle"]] + .0001]
                    if forbidden:
                        row.update(status="rejected", phase=phase, offset_slot_m=offset.tolist(),
                                   contacts=forbidden)
                        break
                    limits = {c["obstacle"]: min(limits[c["obstacle"]], c["depth_m"]) for c in contacts}
                if "status" in row:
                    break
                start = end
            else:
                row.update(status="nominal_payload_path_clear",
                           final_offset_slot_m=ends[-1][1].tolist())
                admitted = True
            if row.get("phase") == "shift" or row["status"] == "nominal_payload_path_clear":
                break
    return dict(report, status="nominal_payload_candidate_found" if admitted else "no_nominal_payload_candidate")


def pivot_contact_audit(scene, start, center, trials, resting_gates):
    """Audit the same named twists about the same slot center, without control feedback."""
    initial = scene.contacts(start)
    active = {}
    for c in initial:
        label, depth = c["obstacle"], c["depth_m"]
        allowed = support_only([c]) or (label.rpartition("_")[0] in resting_gates
                                         and depth is not None and depth <= .003)
        if not allowed:
            return dict(status="initial_overlap", initial=initial)
        active[label] = depth
    rows = []
    for trial in trials:
        limits = active.copy()
        path = dict(move_slot_m=trial["move_slot_m"], axis_slot=trial["axis_slot"], degrees=trial["degrees"])
        rows.append(path)
        for i in range(1, 25):
            t = i / 24.
            rot = Rotation.from_rotvec(np.asarray(trial["axis_slot"]) * np.deg2rad(t * trial["degrees"]))
            pose = start.copy()
            pose[:3, :3] = rot.as_matrix() @ start[:3, :3]
            pose[:3, 3] = center + rot.apply(start[:3, 3] - center) + t * np.asarray(trial["move_slot_m"])
            contacts = scene.contacts(pose)
            refused = [c for c in contacts if (c["obstacle"] not in limits or c["depth_m"] is None
                       or i >= 12 or c["depth_m"] > limits[c["obstacle"]] + .0001)]
            if refused:
                path.update(status="rejected", sample=i, contacts=refused)
                break
            limits = {c["obstacle"]: min(limits[c["obstacle"]], c["depth_m"]) for c in contacts}
        else:
            path.update(status="geometry_clear", samples=24)
    return dict(status="sampled_payload_only", initial=initial, trials=rows)


def rotation_screen(scene, pose, height, toward_lane):
    contacts = scene.contacts(pose)
    if not support_only(contacts):
        return dict(status="initial_overlap", tested=0, initial=contacts)
    initial = {c["obstacle"]: c["depth_m"] for c in contacts}
    middle = pose[:3, 3] + pose[:3, 2] * height / 2.
    accepted = []
    rejections = {}
    trials = list(product((.002, .004, .006), (0, 1, 2), (-4, -2, -1, 1, 2, 4)))
    for shift, axis, degrees in trials:
        limits = initial.copy()
        for i, s in enumerate(np.linspace(0., 1., 13)[1:], 1):
            end = pose.copy()
            end[:3, :3] = Rotation.from_rotvec(np.eye(3)[axis] * np.deg2rad(degrees * s)).as_matrix() @ pose[:3, :3]
            end[:3, 3] = middle + np.array([toward_lane * shift * s, 0., 0.]) - end[:3, 2] * height / 2.
            current = scene.contacts(end)
            invalid = next((c for c in current if c["depth_m"] is None
                            or c["obstacle"] not in limits or i >= 6
                            or c["depth_m"] > limits[c["obstacle"]] + .0001), None)
            if invalid is not None:
                label = invalid["obstacle"]
                rejections[label] = rejections.get(label, 0) + 1
                break
            limits = {c["obstacle"]: min(limits[c["obstacle"]], c["depth_m"]) for c in current}
        else:
            accepted.append(dict(shift_m=toward_lane * shift, axis="xyz"[axis], degrees=degrees))
    return dict(status="sampled", tested=len(trials), admitted=accepted, rejected_by_obstacle=rejections)


def payload_clearance(scene, frame, truth_world, fits):
    truth = np.linalg.solve(frame, truth_world)

    def scan(pose):
        steps = []
        for delta in ((0, 0, 0), (-1, 0, 0), (1, 0, 0), (0, -1, 0),
                      (0, 1, 0), (0, 0, 1), (-1, 0, 1), (1, 0, 1)):
            for distance in ((0,) if delta == (0, 0, 0) else (.002, .005, .008)):
                shift = distance * np.asarray(delta)
                shifted = pose.copy()
                shifted[:3, 3] += shift
                steps.append(dict(shift_slot_m=shift.tolist(), contacts=scene.contacts(shifted)))
        return steps

    reports = dict(oracle=scan(truth))
    for name_fit, fit in fits.items():
        observed = visual_matrix(fit["after"])
        half_height = [0., 0., fit["height_m"] / 2, 1.]
        reports[name_fit] = dict(
            fit=fit["after"],
            center_error_m=float(np.linalg.norm((observed - truth) @ half_height)),
            axis_error_deg=float(np.rad2deg(np.arccos(np.clip(observed[:3, 2] @ truth[:3, 2], -1, 1)))),
            samples=scan(observed),
        )
    preferred = fits.get("shelf_constrained_rgbd") or fits.get("near_rgbd") or fits["far_rgbd"]
    observed = visual_matrix(preferred["after"])
    height = preferred["height_m"]
    toward_lane = float(np.sign(preferred["landing_origin_m"][0] - (observed @ [0., 0., height / 2, 1.])[0]))
    rotation = {
        "visual": rotation_screen(scene, observed, height, toward_lane),
        "oracle": rotation_screen(scene, truth, height, toward_lane),
    } if toward_lane != 0 else {"status": "already_laterally_aligned"}
    return dict(target=scene.label, obstacles_checked=len(scene.obstacles), poses=reports, rotation_screen=rotation,
                scope="sampled payload geometry only; excludes gripper, continuous motion and dynamics")
