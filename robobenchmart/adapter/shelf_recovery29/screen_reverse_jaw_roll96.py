"""Compare shelf-supported can roll paths from the reviewed reverse-jaw approaches."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from full_shelf_contact_bump96 import bump
from full_shelf_recipe_close96 import pose_distance, verify_open_replay
from full_shelf_recovery_probe import matrix
from full_shelf_visual_probe import IMPULSES, run
from payload_geometry import visual_matrix
from recovery import Rejected
from screen_supported_roll_arm96 import common_closed_jaws, front_setback, preview_supported_release, roll_arm_path
from shared_exit import SharedExitCheck
from supported_can_roll96 import deck_bounds, screen, supported_poses


def load_candidates(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("reverse-jaw approach archive digest changed")
    trial, = json.loads(data)["trials"]
    if trial["case"] != "CherrySodaCan" or trial["impulse"] != "cherry_pivot_threshold":
        raise ValueError("reverse-jaw archive is for a different target or disturbance")
    active = trial["active_view"]
    grasp = active["grasp_screen"]
    if (grasp["arm_commands"] or grasp["closure_commands"]
            or grasp.get("approach_hint") != {"axial_offset_m": 0., "jaw_side": -1.}):
        raise ValueError("expected the dry mid-body reverse-jaw screen")
    candidates = [(i, row) for i, row in enumerate(grasp["candidates"])
                  if row.get("jaw_side") == -1. and row.get("matched_pads")
                  and len(row.get("bilateral_checks", [])) == 3
                  and row.get("approach", {}).get("status") == "open_approach_checked"]
    if not 1 <= len(candidates) <= 5:
        raise ValueError("expected one to five checked reverse-jaw approaches")
    return visual_matrix(active["observation"]["catalog_pose"]), candidates


def extend_lateral_prefix(path, extension):
    if not np.isfinite(extension) or abs(extension) > .006:
        raise ValueError("extra shelf slide must be within the six millimeter comparison window")
    if not extension:
        return path.copy()
    turns = np.flatnonzero(np.max(abs(path[:, :3, :3] - path[0, :3, :3]), axis=(1, 2)) > 1e-8)
    if not len(turns) or turns[0] < 2:
        raise ValueError("lateral extension requires a verified straight segment before the roll")
    last = int(turns[0]) - 1
    if extension * (path[last, 0, 3] - path[0, 0, 3]) <= 0.:
        raise ValueError("extra lateral motion must continue toward the original slot")
    stages = np.repeat(path[last:last+1], 1 + int(np.ceil(abs(extension) / .0005)), axis=0)
    stages[:, 0, 3] += np.linspace(0., extension, len(stages))
    tail = path[last:].copy()
    tail[:, 0, 3] += extension
    return np.vstack((path[:last], stages[:-1], tail))


def turn_about_can_axis(path, angle_deg):
    if not np.isfinite(angle_deg) or abs(angle_deg) > 12.:
        raise ValueError("can-axis turn exceeds the reviewed twelve degree window")
    tilt = np.rad2deg(np.arccos(np.clip(path[:, 2, 2], -1., 1.)))
    phase = np.clip((70. - tilt) / (70. - 32.), 0., 1.)
    phase = phase**2 * (3. - 2. * phase)
    turn = Rotation.from_euler("z", phase * angle_deg, degrees=True).as_matrix()
    moved = path.copy()
    moved[:, :3, :3] = path[:, :3, :3] @ turn
    return moved


def steer_about_deck_support(path, surface, angle_deg):
    if not np.isfinite(angle_deg) or abs(angle_deg) > 8.:
        raise ValueError("deck steering exceeds the eight degree diagnostic window")
    moved = path.copy()
    for pose, dest in zip(path, moved):
        tilt = np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.)))
        phase = np.clip((65. - tilt) / 35., 0., 1.)
        if phase == 0.:
            continue
        yaw = Rotation.from_euler("z", angle_deg * phase**2 * (3. - 2. * phase), degrees=True).as_matrix()
        skin = surface @ pose[:3, :3].T + pose[:3, 3]
        anchor = skin[skin[:, 2] <= skin[:, 2].min() + .001].mean(axis=0)
        dest[:3, :3] = yaw @ pose[:3, :3]
        dest[:3, 3] = anchor + yaw @ (pose[:3, 3] - anchor)
    return moved


def eligible_release_waypoints(path, checked_waypoints, *, scan_window=False):
    end = checked_waypoints - 1
    if not 0 <= end < len(path):
        return []
    indices = range(end, -1, -1) if scan_window else (end,)
    candidates = []
    for i in indices:
        tilt = float(np.rad2deg(np.arccos(np.clip(path[i, 2, 2], -1., 1.))))
        if 8. < tilt <= 20.:
            candidates.append(i)
        if len(candidates) == 14:
            break
    return candidates


def detour_inboard(pose, lateral_m, inboard_m):
    if not 0. < abs(lateral_m) <= .008 or not 0. < inboard_m <= .0065:
        raise ValueError("shelf detour exceeds the reviewed lateral or inboard range")
    count = int(np.ceil((abs(lateral_m) + inboard_m) / .00025)) + 1
    u = np.linspace(0., 1., count)

    def smooth(phase):
        s = np.clip(phase, 0., 1.)
        return s**2 * (3. - 2. * s)

    waypoints = np.repeat(pose[None], count, axis=0)
    waypoints[:, 0, 3] += lateral_m * smooth(u / .60)
    waypoints[:, 1, 3] += inboard_m * smooth((u - .40) / .60)
    return waypoints


def continue_roll_from_detour(checker, initial, detour, carry, closed, surface, limits, height, nominal_xy):
    prefix = carry["checked_waypoints"]
    trials = []
    for index in (prefix - 1, prefix - 4):
        if index < 1 or detour[index, 1, 3] - detour[0, 1, 3] < .001:
            continue
        detail = dict(detour_index=index, actual_inboard_m=float(detour[index, 1, 3] - detour[0, 1, 3]))
        trials.append(detail)
        try:
            roll = np.asarray([pose for pose, _ in supported_poses(detour[index], surface, limits[0], 1,
                                                                  rolling_contact=True, near_upright=True)])
        except Rejected as exc:
            detail["reason"] = str(exc)
            continue
        resumed = roll_arm_path(checker, initial, roll, closed, surface, limits, transport=True,
                                resume_arm=carry["arm_path_rad"][index])
        detail["roll"] = resumed
        detail["release_windows"] = []
        for release_index in eligible_release_waypoints(roll, resumed["checked_waypoints"], scan_window=True):
            q = closed.copy()
            q[checker.indices] = resumed["arm_path_rad"][release_index]
            release = preview_supported_release(checker, initial, roll[release_index], q, surface, limits,
                                                height, nominal_xy, transport=True)
            detail["release_windows"].append(dict(roll_index=release_index, preview=release))
            if release["status"] == "roll_release_geometry_checked":
                poses = np.concatenate((detour[:index], roll[:release_index+1]))
                arm = carry["arm_path_rad"][:index] + resumed["arm_path_rad"][:release_index+1]
                return trials, (poses, arm)
    return trials, None


def screen_inboard_detour(checker, initial, path, checked, closed, surface, limits, height, nominal_xy, *, resume_roll=False):
    end = checked["checked_waypoints"] - 1
    admissible = eligible_release_waypoints(path, end + 1, scan_window=True)
    trials = []
    for index in (i for i in (end, end - 6) if i in admissible):
        for lateral in (.008, -.008):
            if resume_roll and (index != end - 6 or lateral < 0.):
                continue
            detour = detour_inboard(path[index], lateral, .0065)
            carry = roll_arm_path(checker, initial, detour, closed, surface, limits, transport=True,
                                  resume_arm=checked["arm_path_rad"][index])
            row = dict(roll_index=index, lateral_m=lateral, inboard_m=.0065, carry=carry)
            trials.append(row)
            if carry["status"] != "roll_arm_geometry_checked":
                if resume_roll:
                    row["continued_roll"], resumed = continue_roll_from_detour(checker, initial, detour, carry, closed,
                                                                              surface, limits, height, nominal_xy)
                    if resumed is not None:
                        poses, arm = resumed
                        row["payload_path_shelf"] = np.concatenate((path[:index], poses)).tolist()
                        row["arm_path_rad"] = checked["arm_path_rad"][:index] + arm
                        return trials, True
                continue
            q = closed.copy()
            q[checker.indices] = carry["arm_path_rad"][-1]
            release = preview_supported_release(checker, initial, detour[-1], q, surface, limits, height,
                                                nominal_xy, transport=True)
            row["release"] = release
            if release["status"] == "roll_release_geometry_checked":
                row["payload_path_shelf"] = np.concatenate((path[:index], detour)).tolist()
                row["arm_path_rad"] = checked["arm_path_rad"][:index] + carry["arm_path_rad"]
                return trials, True
    return trials, False


def reseat_before_open(checker, initial, path, checked, closed, surface, limits, height, nominal_xy):
    passed = checked["checked_waypoints"]
    info = []
    for index in (passed - 1, passed - 3, passed - 5):
        if index < 0 or not 12. <= np.rad2deg(np.arccos(np.clip(path[index, 2, 2], -1., 1.))) <= 20.:
            continue
        for shift in (.001, .002, .003):
            straight = np.repeat(path[index:index+1], 1 + int(np.ceil(shift / .0005)), axis=0)
            straight[:, 1, 3] += np.linspace(0., shift, len(straight))
            resumed = checked["arm_path_rad"][index]
            result = roll_arm_path(checker, initial, straight, closed, surface, limits, transport=True,
                                   resume_arm=resumed)
            row = dict(roll_index=index, inward_m=shift, carry=result)
            info.append(row)
            if result["status"] != "roll_arm_geometry_checked":
                continue
            q = closed.copy()
            q[checker.indices] = result["arm_path_rad"][-1]
            release = preview_supported_release(checker, initial, straight[-1], q, surface, limits, height,
                                                nominal_xy, transport=True)
            row["release"] = release
            if release["status"] == "roll_release_geometry_checked":
                row["payload_path_shelf"] = np.concatenate((path[:index], straight)).tolist()
                row["arm_path_rad"] = checked["arm_path_rad"][:index] + result["arm_path_rad"]
                return info, True
    return info, False


def probe(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, deck_mesh,
          reference, candidates, extra_lateral, test_reseat, test_axis_turn, axis_release_bracket,
          preview_end_release=False, closer_landing=False, reseat_setback_m=.009, steer_release=False,
          closer_steered_landing=False, alternate_steered_grasps=False, clock_steered_grasp=False,
          scan_release_window=False, inboard_detour=False, resume_inboard_roll=False):
    report = screen(hold, shelf, target, before, settled, nominal, search, model, out, planner=planner,
                    deck_mesh=deck_mesh, rolling_contact=True)
    if report["status"] != "deck_roll_payload_geometry_checked":
        return report
    initial = visual_matrix(report["observation"]["catalog_pose"])
    m, deg = pose_distance(reference, initial)
    report.update(status="reverse_jaw_roll_rejected", reference_error=dict(m=m, deg=deg), candidate_checks=[])
    if m > .0005 or deg > .5:
        return dict(report, reason="current RGB-D pose differs from the reviewed approach")
    x_slide = next((row for row in report["checks"] if row["direction"] == 1 and abs(row["slide_x_m"]) == .006
                    and row.get("nominal_payload_path_shelf")), None)
    if x_slide is None:
        return dict(report, reason="could not reproduce the supported lateral slide and roll path")
    deck_z = float(nominal[0, 2] + .004)
    limits = (deck_z, *deck_bounds(deck_mesh, deck_z))
    surface = model.support_points(144)
    for index, row in candidates:
        if (extra_lateral or test_reseat or test_axis_turn) and index != 9:
            continue
        entry = dict(archive_index=index, approach_angle_deg=row["approach_angle_deg"],
                     insertion_radius_fraction=row["insertion_radius_fraction"], arm_checks=[])
        report["candidate_checks"].append(entry)
        try:
            checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
            opened = np.asarray(row["approach"]["arm_path_rad"], dtype=float)
            if opened.ndim != 2 or opened.shape[1] != 7 or not len(opened) or not np.isfinite(opened).all():
                raise Rejected("archived open approach does not contain finite arm waypoints")
            entry["rechecked_open_samples"] = verify_open_replay(checker, initial, opened)
            closed = checker.start.copy()
            closed[checker.indices] = opened[-1]
            closed[checker.jaws] = row["bilateral_checks"][0]["jaws_m"]
            closed, entry["closure"] = common_closed_jaws(checker, initial, closed, checker.start[checker.jaws])
            if closed is None:
                raise Rejected(entry["closure"]["reason"])
            extensions = (np.copysign(.003, x_slide["slide_x_m"]), np.copysign(.006, x_slide["slide_x_m"])) if extra_lateral else (0.,)
            for extra in extensions:
                extended = extend_lateral_prefix(np.asarray(x_slide["nominal_payload_path_shelf"], dtype=float), extra)
                if clock_steered_grasp:
                    settings = [(.006, 12.), (.006, -12.)]
                elif closer_steered_landing:
                    settings = [(.0055, 0.), (.005, 0.)]
                elif steer_release:
                    settings = [(.006, 0.)]
                elif closer_landing:
                    settings = [(value, 0.) for value in (.0055, .005, .004)]
                elif axis_release_bracket:
                    settings = [(.007, 12.), (.008, 12.)]
                elif test_axis_turn:
                    settings = [(.006, angle) for angle in (12., 6., -6., -12.)]
                else:
                    setbacks = (reseat_setback_m,) if test_reseat else ((0., .004, .006) if extra_lateral else (0., .006, .009))
                    settings = [(value, 0.) for value in setbacks]
                fixed_steering = (closer_steered_landing or alternate_steered_grasps or clock_steered_grasp
                                  or scan_release_window or inboard_detour)
                directions = (8.,) if fixed_steering else ((-8., 8.) if steer_release else (0.,))
                for setback, axis_turn, steering in ((s, a, d) for s, a in settings for d in directions):
                    path = front_setback(extended, setback, lateral_first=True)
                    if steering:
                        path = steer_about_deck_support(path, surface, steering)
                    if axis_turn:
                        path = turn_about_can_axis(path, axis_turn)
                    checked = roll_arm_path(checker, initial, path, closed, surface, limits, transport=True)
                    end = checked["checked_waypoints"] - 1
                    checked["last_tilt_deg"] = float(np.rad2deg(np.arccos(np.clip(path[end, 2, 2], -1., 1.)))) if end >= 0 else None
                    entry["arm_checks"].append(dict(checked, front_setback_m=setback, extra_lateral_m=extra,
                                                    axis_turn_deg=axis_turn, support_steering_deg=steering))
                    indices = (eligible_release_waypoints(path, end + 1, scan_window=scan_release_window)
                               if test_axis_turn or preview_end_release else [])
                    checks = []
                    for release_index in indices:
                        closed_at_end = closed.copy()
                        closed_at_end[checker.indices] = checked["arm_path_rad"][release_index]
                        preview = preview_supported_release(checker, initial, path[release_index], closed_at_end, surface,
                            limits, float(model.z[-1]), nominal[:, :2].mean(axis=0), transport=True)
                        if scan_release_window:
                            checks.append(dict(index=release_index, preview=preview))
                            entry["arm_checks"][-1]["release_window"] = checks
                        else:
                            entry["arm_checks"][-1]["near_upright_release"] = preview
                        if preview["status"] == "roll_release_geometry_checked":
                            entry["roll_path_shelf"] = path[:release_index+1].tolist()
                            entry["release_waypoint"] = release_index
                            entry["open_approach_arm_rad"] = opened.tolist()
                            return dict(report, status="reverse_jaw_roll_release_geometry_checked",
                                        chosen_archive_index=index)
                    if test_reseat:
                        entry["reseat_checks"], success = reseat_before_open(checker, initial, path, checked, closed,
                            surface, limits, float(model.z[-1]), nominal[:, :2].mean(axis=0))
                        if success:
                            entry["open_approach_arm_rad"] = opened.tolist()
                            return dict(report, status="reverse_jaw_reseat_release_geometry_checked", chosen_archive_index=index)
                    if inboard_detour:
                        entry["inboard_detours"], success = screen_inboard_detour(checker, initial, path, checked, closed,
                            surface, limits, float(model.z[-1]), nominal[:, :2].mean(axis=0), resume_roll=resume_inboard_roll)
                        if success:
                            entry["open_approach_arm_rad"] = opened.tolist()
                            return dict(report, status="reverse_jaw_reseat_release_geometry_checked", chosen_archive_index=index)
                    if checked["status"] == "roll_arm_geometry_checked":
                        entry["roll_path_shelf"] = path.tolist()
                        entry["open_approach_arm_rad"] = opened.tolist()
                        return dict(report, status="reverse_jaw_roll_geometry_checked", chosen_archive_index=index)
        except Rejected as exc:
            entry["reason"] = str(exc)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "recipe", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--recipe-sha256", required=True)
    p.add_argument("--test-extra-lateral", action="store_true")
    p.add_argument("--test-reseat", action="store_true")
    p.add_argument("--test-axis-turn", action="store_true")
    p.add_argument("--axis-release-bracket", action="store_true")
    a = p.parse_args()
    root, stations = a.root.resolve(strict=True), a.aligned_stations.resolve(strict=True)
    reference, candidates = load_candidates(a.recipe, a.recipe_sha256)
    if sum((a.test_extra_lateral, a.test_reseat, a.test_axis_turn)) > 1:
        p.error("only one reviewed reverse-jaw comparison can run at a time")
    if a.axis_release_bracket and not a.test_axis_turn:
        p.error("the release bracket requires the reviewed positive-axis turn")
    if (a.test_extra_lateral or a.test_reseat or a.test_axis_turn) and not any(index == 9 for index, _ in candidates):
        p.error("this comparison requires the best measured reverse-jaw approach")
    shelf = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    profile = "cherry_pivot_threshold"
    IMPULSES[profile] = 0., 0.
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", "CherrySodaCan", True, selected_impulse=profile,
        scan=partial(probe, planner=root / "recovery_full_shelf.Je35cnRJ/frozen_fixture/frame_consistent_planner.py",
                     deck_mesh=shelf / "scene/shelf_metal_lateral_gap2.glb", reference=reference, candidates=candidates,
                     extra_lateral=a.test_extra_lateral, test_reseat=a.test_reseat, test_axis_turn=a.test_axis_turn,
                     axis_release_bracket=a.axis_release_bracket),
        published_shelf=shelf, aligned_stations=(stations, hashlib.sha256(stations.read_bytes()).hexdigest()),
        disturbance=partial(bump, speed_budget=None))
