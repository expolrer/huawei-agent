"""Check a guarded inward slide while a near-upright bottle is still supported."""

import argparse
from functools import partial
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dataset_station import capture
from full_shelf_active_view import entity_names
from full_shelf_contact_release import execute_departure, plan_departure, planner_contacts, scene_contacts
from full_shelf_recovery_probe import matrix
from full_shelf_supported_departure import front_support_margin, visual_departure_check
from full_shelf_supported_pivot import checked_plan, execute_checked, test_pivot
from full_shelf_supported_wrist import adaptive_support_nodes, rotate_about_point, slow_segments
from full_shelf_temporal_track import observe_with_prior
from full_shelf_visual_probe import run, sensor_views
from payload_geometry import support_only, visual_matrix
from recovery import Rejected
from shared_exit import SharedExitCheck


def lower_contact_goal(palm, axis, outward, height, drop, model):
    goal = palm.copy()
    radial_change = np.interp(height - drop, model.z, model.radius) - np.interp(height, model.z, model.radius)
    goal[:3, 3] += -drop * axis + radial_change * outward
    return goal


def plan_lower_contact(checker, fit, model, dt, *, coupled_pitch=False, incremental=False):
    pose = visual_matrix(fit)
    seed = checker.start.copy()
    fk = checker.pp.pinocchio_model
    fk.compute_forward_kinematics(seed)
    palm = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    observed = checker.scene.plan_from_slot @ pose
    axis = observed[:3, 2]
    rel = palm[:3, 3] - observed[:3, 3]
    height = float(rel @ axis)
    outward = rel - height * axis
    if not .075 < height < model.z[-1] - .025 or np.linalg.norm(outward) < .01:
        raise Rejected("no valid supported side contact for lowering")
    outward /= np.linalg.norm(outward)
    pair = tuple(sorted((checker.label, "gripper_link")))
    mask = np.ones(len(seed), dtype=bool)
    mask[checker.indices] = False
    result = dict(status="lower_contact_geometry_rejected", start_height_m=height, candidates=[])
    modes = ((.008, 4.), (.008, -4.), (.016, 4.), (.016, -4.)) if coupled_pitch else (
        (.016, 0.), (.008, 0.), (.024, 0.))
    if incremental:
        modes = ((.002, 1.), (.002, -1.))
    for drop, pitch in modes:
        if height - drop <= .045:
            continue
        row = dict(drop_m=drop, pitch_deg=pitch, hypotheses=[])
        result["candidates"].append(row)

        def pose_at(u):
            lower = lower_contact_goal(palm, axis, outward, height, drop * u, model)
            if pitch == 0.:
                return lower
            h = height - drop * u
            anchor = observed[:3, 3] + h * axis + np.interp(h, model.z, model.radius) * outward
            turn = Rotation.from_rotvec(np.deg2rad(pitch * u) * palm[:3, 1]).as_matrix()
            return rotate_about_point(lower, anchor, turn)

        nodes, row["keyframes"] = adaptive_support_nodes(checker, pose, seed, mask, pose_at, outward, pair)
        if len(nodes) != 4:
            continue
        start = seed[checker.indices]
        path = slow_segments(start, nodes, dt)
        if len(path) > 180:
            row["reason"] = "lowering would exceed the slow support motion budget"
            continue
        previous = np.vstack((start, path[:-1]))
        probes = np.stack(((previous + path) / 2., path), axis=1).reshape(-1, 7)
        for shift in (0, 1, -1):
            variant = pose.copy()
            variant[0, 3] += shift * .001
            checker.place(variant, seed)
            initial = planner_contacts(checker.world)
            entry = dict(lateral_mm=shift, checked=0, start_depth_m=initial.get(pair))
            row["hypotheses"].append(entry)
            if set(initial) != {pair} or initial[pair] > .0006:
                break
            for q in probes:
                checker.world.set_qpos_all(q)
                contacts = planner_contacts(checker.world)
                if set(contacts) != {pair} or not 0. <= contacts[pair] <= min(.00065, initial[pair] + .00008):
                    entry["rejected_pairs"] = [dict(pair=k, depth_m=v) for k, v in contacts.items()]
                    break
                entry["checked"] += 1
            if entry["checked"] != len(probes):
                break
        if len(row["hypotheses"]) == 3 and row["hypotheses"][-1]["checked"] == len(probes):
            return dict(result, status="lower_contact_geometry_checked", arm_path=path.tolist(),
                        drop_m=drop, pitch_deg=pitch)
    return result


def verify_slide(checker, fit, plan, *, midpoints=False):
    travel = plan["planned_inward_slide_m"]
    if not .001 <= travel <= .003:
        raise Rejected("slide is outside the verified 1 to 3 mm window")
    arm = np.asarray(plan["arm_path"], dtype=float)
    u = np.linspace(0., 1., len(arm))
    progress = u**3 * (10. - 15. * u + 6. * u**2)
    z = plan["chosen"]["upward_relief_m"] * plan["chosen"]["gain"]
    path = np.repeat(visual_matrix(fit)[None], len(arm), axis=0)
    path[:, 1:3, 3] += progress[:, None] * np.array([travel, z])
    if midpoints:
        sample_arm = np.repeat(arm, 2, axis=0)[:-1]
        sample_pose = np.repeat(path, 2, axis=0)[:-1]
        sample_arm[1::2] = (arm[:-1] + arm[1:]) / 2.
        sample_pose[1::2, :3, 3] = (path[:-1, :3, 3] + path[1:, :3, 3]) / 2.
        arm, path = sample_arm, sample_pose
    return verify_supported_motion(checker, arm, path)


def verify_supported_motion(checker, arm, path):
    if path.shape != (len(arm), 4, 4) or not np.isfinite(path).all():
        raise Rejected("supported motion has no finite package sweep")
    tool = tuple(sorted((checker.label, "gripper_link")))
    rows = []
    for shift in (0, 1, -1):
        poses = path.copy()
        poses[:, 0, 3] += shift * .001
        start_hits = checker.scene.contacts(poses[0])
        if not support_only(start_hits):
            raise Rejected("observed bottle overlaps something other than the support")
        bounds = {c["obstacle"]: c["depth_m"] for c in start_hits}
        peak = 0.
        for q, pose in zip(arm, poses):
            active = checker.scene.contacts(pose)
            if not support_only(active) or any(c["obstacle"] not in bounds
                    or c["depth_m"] > bounds[c["obstacle"]] + .00025 for c in active):
                raise Rejected(f"moving bottle meets a fixture or neighbor at lateral offset {shift} mm")
            joint = checker.start.copy()
            joint[checker.indices] = q
            checker.place(pose, joint)
            contacts = planner_contacts(checker.world)
            if set(contacts) - {tool} or contacts.get(tool, 0.) > .0015:
                raise Rejected(f"slide introduces arm contact at lateral offset {shift} mm")
            peak = max(peak, contacts.get(tool, 0.))
        rows.append(dict(lateral_mm=shift, samples=len(arm), peak_palm_depth_m=peak))
    return rows


def inward_pitch_deg(fit):
    axis = fit["upright"]
    return float(np.rad2deg(np.arctan2(axis[1], axis[2])))


def slide_readback(before, after, planned_travel):
    gain = float(after["origin_m"][1] - before["origin_m"][1])
    pitch = inward_pitch_deg(after)
    lateral = float(after["origin_m"][0] - before["origin_m"][0])
    verified = (.001 <= gain <= planned_travel + .001 and abs(lateral) <= .001
                and 5. <= pitch <= 7. and abs(pitch - inward_pitch_deg(before)) <= .7)
    return dict(visual_foot_inward_gain_m=gain, visual_foot_lateral_m=lateral,
                visual_final_pitch_deg=pitch, inward_progress_verified=verified)


def probe_rolled_slide(hold, shelf, target, before, nominal, search, model, out, planner, roll, stock):
    row = dict(status="rolled_slide_not_admitted", arm_commands=0, closure_commands=0,
               independent_standing=False)
    if roll["status"] != "inward_roll_supported_only" or not roll["inward_roll_steps"]:
        return dict(row, reason="the guarded roll did not reach its supported terminal state")
    last = roll["inward_roll_steps"][-1]
    fit = last["observation"]["catalog_pose"]
    if not 5.8 <= inward_pitch_deg(fit) <= 6.7 or not last["motion"]["still_supported_by_arm"]:
        return dict(row, reason="the latest depth fit or sustained palm contact is outside the rolled-slide gate")
    frame = matrix(shelf)
    try:
        plan = checked_plan(hold.env, shelf, target, fit, model, nominal, planner, mode="slide")
        row["plan"] = plan
        if plan["status"] != "supported_pivot_checked":
            return dict(row, reason="no checked path for the supported slide")
        row["hypotheses"] = verify_slide(SharedExitCheck(hold.env, target, frame, planner), fit, plan, midpoints=True)
    except Rejected as exc:
        return dict(row, reason=str(exc))
    # Hold the tilt rather than accepting an increase in pitch as a translation.
    motion = execute_checked(hold, shelf, target, np.asarray(plan["arm_path"]),
                             retain_palm_contact=True, inward_roll_deg=0.)
    obs = hold.env.get_obs()
    capture(obs, out / "after_rolled_slide.npz", include_right_head=True)
    fresh, _, _ = observe_with_prior(before, sensor_views(obs, np.linalg.inv(frame)), nominal, search, model, fit)
    row.update(arm_commands=motion["arm_commands"], motion=motion, observation=fresh,
               cumulative_neighbor_m=max(float(np.linalg.norm(matrix(actor)[:3, 3] - start))
                                         for actor, start in stock))
    if motion["status"] != "supported_pivot_executed" or row["cumulative_neighbor_m"] > .0015:
        return dict(row, status="rolled_slide_guarded_stop")
    if "catalog_pose" not in fresh:
        return dict(row, status="rolled_slide_pose_unverified")
    row.update(slide_readback(fit, fresh["catalog_pose"], plan["planned_inward_slide_m"]))
    return dict(row, status="rolled_slide_progress" if row["inward_progress_verified"]
                else "rolled_slide_no_verified_progress")


def probe_inward_roll(hold, shelf, target, before, nominal, search, model, out, *, fit, planner, result,
                      roll_steps, deck_mesh, normal_rest, on_supported_pose=None):
    frame = matrix(shelf)
    inverse = np.linalg.inv(frame)
    anchor = matrix(target)
    stock = [(other, matrix(other)[:3, 3]) for other in hold.env.actors["products"].values() if other is not target]
    steps = result["inward_roll_steps"] = []
    for i in range(roll_steps):
        before_deg = inward_pitch_deg(fit)
        if before_deg >= 6.4:
            break
        row = dict(step=i + 1, before_deg=before_deg)
        steps.append(row)
        try:
            plan = checked_plan(hold.env, shelf, target, fit, model, nominal, planner, mode="inward_roll")
            row["plan"] = plan
            if plan["status"] != "supported_pivot_checked":
                return dict(result, status="inward_roll_geometry_rejected")
            arm = np.asarray(plan["arm_path"], dtype=float)
            row["hypotheses"] = verify_supported_motion(SharedExitCheck(hold.env, target, frame, planner),
                                                         arm, np.asarray(plan["package_path_shelf"], dtype=float))
        except Rejected as exc:
            return dict(result, status="inward_roll_geometry_rejected", reason=str(exc))
        motion = execute_checked(hold, shelf, target, arm, retain_palm_contact=True, retained_pose=anchor,
                                 inward_roll_deg=plan["planned_inward_roll_deg"])
        row["motion"] = motion
        row["cumulative_neighbor_m"] = max(float(np.linalg.norm(matrix(other)[:3, 3] - start))
                                           for other, start in stock)
        obs = hold.env.get_obs()
        capture(obs, out / f"after_inward_roll_{i + 1:02}.npz", include_right_head=True)
        fresh, _, points = observe_with_prior(before, sensor_views(obs, inverse), nominal, search, model, fit)
        row["observation"] = fresh
        if motion["status"] != "supported_pivot_executed" or row["cumulative_neighbor_m"] > .0015:
            return dict(result, status="inward_roll_guarded_stop")
        if "catalog_pose" not in fresh:
            return dict(result, status="inward_roll_pose_unverified")
        fit = fresh["catalog_pose"]
        row["after_deg"] = inward_pitch_deg(fit)
        if row["after_deg"] <= before_deg + .15:
            return dict(result, status="inward_roll_no_measured_progress")
        if on_supported_pose is not None and (handoff := on_supported_pose(i + 1, fit)) is not None:
            return dict(result, status=handoff["status"], handoff=handoff,
                        closure_commands=handoff.get("closure_commands", 0))
        if deck_mesh is not None:
            try:
                margin = front_support_margin(deck_mesh, nominal[0, 2] + .004, fit)
                margin["centerline_screen_m"] = (fit["origin_m"][1] + .45 * model.z[-1] * fit["upright"][1]
                                                 - margin["deck_front_y_m"])
                result["support_screen"] = margin
                if margin["centerline_screen_m"] < .001 or points is None:
                    continue
                deck = plan_departure(hold.env, shelf, target, points, planner, spans=(.002, .004),
                                      front_normal_only=normal_rest)
                result["test_rest_plan"] = deck
                if deck["status"] != "departure_path_checked":
                    return dict(result, status="inward_roll_rest_path_rejected")
                path = np.asarray(deck["arm_path"], dtype=float)
                checks = visual_departure_check(hold, frame, target, fit, path, planner)
                result["test_rest_hypotheses"] = checks
                if len(checks) != 3 or not all(h["passed"] for h in checks):
                    return dict(result, status="inward_roll_rest_path_unverified")
            except Rejected as exc:
                return dict(result, status="inward_roll_rest_path_rejected", reason=str(exc))
            rest = execute_departure(hold, shelf, target, path, require_deck=True)
            result["test_rest"] = rest
            capture(hold.env.get_obs(), out / "after_inward_roll_rest.npz", include_right_head=True)
            return dict(result, status=("inward_roll_independent_deck_support" if rest.get("independent_deck_support")
                                        else "inward_roll_rest_guarded_stop"))
    return dict(result, status="inward_roll_supported_only")


def probe(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, execute_slide, lower_palm,
          coupled_pitch, incremental, increment_count, inward_roll, roll_steps, deck_mesh, normal_rest,
          rolled_slide=False):
    slide_stock = [(actor, matrix(actor)[:3, 3]) for actor in hold.env.actors["products"].values()
                   if actor is not target] if rolled_slide else ()
    pivot = test_pivot(hold, shelf, target, before, settled, nominal, search, model, out,
                       planner=planner, execute=True, max_corrections=14, precise_righting=True)
    result = dict(status=pivot["status"], prior=pivot, independent_standing=False, closure_commands=0,
                  slide_commands=0)
    if pivot["status"] != "visual_upright_candidate_requires_supported_release":
        return result
    if not any("gripper_link" in pair and entity_names(target).intersection(pair)
               for pair in scene_contacts(hold.env)):
        return dict(result, status="missing_physical_palm_support")
    fit = pivot["steps"][-1]["observation"]["catalog_pose"]
    if inward_roll:
        roll = probe_inward_roll(hold, shelf, target, before, nominal, search, model, out, fit=fit,
                                 planner=planner, result=result, roll_steps=roll_steps, deck_mesh=deck_mesh,
                                 normal_rest=normal_rest)
        if rolled_slide:
            roll["rolled_slide"] = probe_rolled_slide(hold, shelf, target, before, nominal, search, model, out,
                                                      planner, roll, slide_stock)
        return roll
    frame = matrix(shelf)
    safety_pose = matrix(target)
    stock = [(actor, matrix(actor)[:3, 3]) for actor in hold.env.actors["products"].values() if actor is not target]
    try:
        if lower_palm:
            rows = result["lower_steps"] = []
            for index in range(increment_count if incremental else 1):
                row = dict(step=index + 1)
                rows.append(row)
                lower = plan_lower_contact(SharedExitCheck(hold.env, target, frame, planner), fit, model,
                                           float(hold.env.control_timestep), coupled_pitch=coupled_pitch,
                                           incremental=incremental)
                row["plan"] = lower
                if lower["status"] != "lower_contact_geometry_checked":
                    return dict(result, status=lower["status"])
                motion = execute_checked(hold, shelf, target, np.asarray(lower["arm_path"]),
                                         retain_palm_contact=True, retained_pose=safety_pose)
                row["motion"] = motion
                obs = hold.env.get_obs()
                capture(obs, out / f"after_lower_contact_{index + 1:02}.npz", include_right_head=True)
                fresh, _, _ = observe_with_prior(before, sensor_views(obs, np.linalg.inv(frame)), nominal, search,
                                                 model, fit)
                row["pose"] = fresh
                row["cumulative_neighbor_m"] = max(float(np.linalg.norm(matrix(actor)[:3, 3] - start))
                                                   for actor, start in stock)
                if (motion["status"] != "supported_pivot_executed" or not motion["still_supported_by_arm"]
                        or row["cumulative_neighbor_m"] > .0015):
                    return dict(result, status="lower_contact_guarded_stop")
                if "catalog_pose" not in fresh:
                    return dict(result, status="lower_contact_pose_unverified")
                fit = fresh["catalog_pose"]
        plan = checked_plan(hold.env, shelf, target, fit, model, nominal, planner, mode="slide")
        result["slide_plan"] = plan
        if plan["status"] != "supported_pivot_checked":
            return dict(result, status="inward_slide_plan_rejected")
        result["hypotheses"] = verify_slide(SharedExitCheck(hold.env, target, frame, planner), fit, plan)
    except Rejected as exc:
        return dict(result, status="inward_slide_rejected", reason=str(exc))
    if not execute_slide:
        return dict(result, status="inward_slide_geometry_checked")
    motion = execute_checked(hold, shelf, target, np.asarray(plan["arm_path"]), retained_pose=safety_pose)
    obs = hold.env.get_obs()
    capture(obs, out / "after_inward_slide.npz", include_right_head=True)
    fresh, _, _ = observe_with_prior(before, sensor_views(obs, np.linalg.inv(frame)), nominal, search, model, fit)
    result.update(status="inward_slide_guarded", motion=motion, fresh_pose=fresh,
                  slide_commands=motion["arm_commands"])
    result["cumulative_neighbor_m"] = max(float(np.linalg.norm(matrix(actor)[:3, 3] - start))
                                          for actor, start in stock)
    if result["cumulative_neighbor_m"] > .0015:
        return dict(result, status="inward_slide_neighbor_guarded")
    if "catalog_pose" in fresh:
        gain = fresh["catalog_pose"]["origin_m"][1] - fit["origin_m"][1]
        result["measured_inward_gain_m"] = gain
        if motion["status"] == "supported_pivot_executed" and gain >= .00035:
            result["status"] = "inward_slide_measured"
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "aligned-stations", "planner", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--execute-slide", action="store_true")
    p.add_argument("--lower-palm", action="store_true")
    p.add_argument("--coupled-pitch", action="store_true")
    p.add_argument("--incremental", action="store_true")
    p.add_argument("--increment-count", type=int, choices=range(1, 5), default=4)
    p.add_argument("--inward-roll", action="store_true")
    p.add_argument("--roll-steps", type=int, choices=range(5, 11), default=5)
    p.add_argument("--test-inward-rest", action="store_true")
    p.add_argument("--normal-rest", action="store_true")
    p.add_argument("--rolled-slide", action="store_true")
    a = p.parse_args()
    if a.inward_roll and (a.lower_palm or a.execute_slide):
        p.error("inward roll is a separate supported-contact experiment")
    if a.test_inward_rest and not a.inward_roll:
        p.error("rest probe requires the guarded inward roll")
    if a.normal_rest and not a.test_inward_rest:
        p.error("normal rest requires the independent deck-support probe")
    if a.rolled_slide and (not a.inward_roll or a.test_inward_rest):
        p.error("rolled slide requires sustained inward roll, without attempting to release the palm")
    if a.coupled_pitch and not a.lower_palm:
        p.error("coupled pitch requires the lower palm probe")
    if a.incremental and not a.coupled_pitch:
        p.error("incremental lowering requires coupled pitch")
    root = a.root.resolve(strict=True)
    stations = a.aligned_stations.resolve(strict=True)
    digest = hashlib.sha256(stations.read_bytes()).hexdigest()
    if digest != "4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9":
        p.error("expected the independently verified 29 alignment receipt")
    published = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", "GenericRedWineBottle", True, "nudge",
        scan=partial(probe, planner=a.planner.resolve(strict=True), execute_slide=a.execute_slide,
                     lower_palm=a.lower_palm, coupled_pitch=a.coupled_pitch, incremental=a.incremental,
                     increment_count=a.increment_count, inward_roll=a.inward_roll, roll_steps=a.roll_steps,
                     deck_mesh=published / "scene/shelf_metal_lateral_gap2.glb" if a.test_inward_rest else None,
                     normal_rest=a.normal_rest, rolled_slide=a.rolled_slide),
        published_shelf=published,
        aligned_stations=(stations, digest))
