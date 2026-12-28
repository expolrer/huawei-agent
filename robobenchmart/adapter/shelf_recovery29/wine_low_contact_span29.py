"""Test whether the same tool can keep the loaded palm patch and reach a low guide point."""

import argparse
from functools import partial
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from carry_check import contact_depths
from full_shelf_recovery_probe import checked, matrix
from full_shelf_supported_grasp import catalog_palm_anchor
from full_shelf_visual_probe import detect, run, sensor_views
from payload_geometry import visual_matrix
from recovery import Rejected
from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf, require_arm_frames
from shared_exit import SharedExitCheck
from wine_initial_support29 import ALIGNMENT_SHA256, physical_palm_contact


def corners(low, high):
    return np.array(list(product(*zip(low, high))))


def shaped_link_corners(link, *, surface_grid=False):
    boxes = []
    for component in link._objs:
        for shape in component.collision_shapes:
            if hasattr(shape, "vertices"):
                v = np.asarray(shape.vertices) * np.asarray(shape.scale)
                low, high = v.min(axis=0), v.max(axis=0)
            elif hasattr(shape, "half_size"):
                half = np.asarray(shape.half_size)
                low, high = -half, half
            else:
                raise Rejected(f"unsupported physical tool bound: {type(shape).__name__}")
            if surface_grid:
                unit = np.array([ijk for ijk in product((0., .5, 1.), repeat=3)
                                 if any(k in (0., 1.) for k in ijk)])
                hull = low + unit * (high - low)
            else:
                hull = corners(low, high)
            local = shape.local_pose.to_transformation_matrix()
            boxes.append(hull @ local[:3, :3].T + local[:3, 3])
    if not boxes:
        raise Rejected(f"missing physical collision shapes for {link.name}")
    return np.vstack(boxes)


def span_upper(palm, finger):
    return float(np.linalg.norm(palm[:, None, :] - finger[None, :, :], axis=-1).max())


def rigid_anchor_goal(old_palm, anchor_plan, fingertip_local, site_plan, spin):
    anchor_local = old_palm[:3, :3].T @ (anchor_plan - old_palm[:3, 3])
    u = old_palm[:3, :3] @ (fingertip_local - anchor_local)
    v = site_plan - anchor_plan
    if min(np.linalg.norm(u), np.linalg.norm(v)) <= .0001:
        raise Rejected("low guide does not define a distinct pivot baseline")
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    cross = np.cross(u, v)
    length = np.linalg.norm(cross)
    dot = float(np.clip(u @ v, -1., 1.))
    if length > 1e-10:
        first = Rotation.from_rotvec(cross / length * np.arctan2(length, dot))
    elif dot >= 0.:
        first = Rotation.identity()
    else:
        axis = np.cross(u, np.eye(3)[np.argmin(abs(u))])
        first = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.pi)
    basis = (Rotation.from_rotvec(v * np.deg2rad(spin)) * first).as_matrix() @ old_palm[:3, :3]
    goal = np.eye(4)
    goal[:3, :3], goal[:3, 3] = basis, anchor_plan - basis @ anchor_local
    return goal


def tangent_penetration(points, wrist, site, inward):
    return float(np.max((points @ wrist[:3, :3].T + wrist[:3, 3] - site) @ inward))


def ranked_wrist_seeds(old_palm, anchor, points, site, inward, errors, upper=None):
    scored = []
    for i in np.flatnonzero(errors <= .008):
        for spin in np.arange(-180., 180., 15.):
            wrist = rigid_anchor_goal(old_palm, anchor, points[i], site, spin)
            penetration = tangent_penetration(points, wrist, site, inward)
            upper_added = 0.
            if upper is not None:
                palm_samples, upper_inward, baseline = upper
                upper_added = max(0., tangent_penetration(palm_samples, wrist, anchor, upper_inward) - baseline)
            turn = Rotation.from_matrix(wrist[:3, :3] @ old_palm[:3, :3].T).magnitude()
            scored.append((abs(penetration - .00015) + 1.5 * upper_added,
                           turn, int(i), float(spin), penetration, wrist))
    alternatives = []
    for row in sorted(scored, key=lambda item: item[:2]):
        if any(Rotation.from_matrix(row[-1][:3, :3] @ prior[-1][:3, :3].T).magnitude() < .08
               for prior in alternatives):
            continue
        alternatives.append(row)
        if len(alternatives) == 3:
            break
    return alternatives


def verify_low_contact(checker, finger_pair, site, inward):
    from mplib.collision_detection.fcl import CollisionRequest

    points = []
    for hit in checker.world.check_collision(CollisionRequest(num_max_contacts=32, enable_contact=True)):
        if tuple(sorted((hit.link_name1, hit.link_name2))) == finger_pair:
            for c in hit.res.get_contacts():
                pos, normal = np.asarray(c.pos), np.asarray(c.normal)
                if np.isfinite(pos).all() and np.isfinite(normal).all() and np.linalg.norm(normal) > 1e-9:
                    points.append(dict(distance_to_low_site_m=float(np.linalg.norm(pos - site)),
                                       normal_alignment=float(abs(normal @ inward) / np.linalg.norm(normal))))
    return points, bool(points and all(p["distance_to_low_site_m"] <= .008 and p["normal_alignment"] >= .55
                                       for p in points))


def endpoint_screen(hold, checker, pose, anchor_plan, candidates, out, *, tangent=False, profile=None):
    import mplib

    from full_shelf_supported_grasp import palm_hypotheses

    pair, variants = palm_hypotheses(checker, pose)
    fk = checker.pp.pinocchio_model
    saved = checker.start.copy()
    fk.compute_forward_kinematics(saved)
    old_palm = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    anchor_local = old_palm[:3, :3].T @ (anchor_plan - old_palm[:3, 3])
    robot = checker.pp
    mask = np.ones(len(saved), dtype=bool)
    mask[checker.indices] = False
    frame = checker.scene.plan_from_slot
    fingers = {j.name: shaped_link_corners(j, surface_grid=True) for j in hold.robot.get_links()
               if j.name in ("l_gripper_finger_link", "r_gripper_finger_link")}
    acm = checker.world.get_allowed_collision_matrix()
    rows, survivors = [], []
    upper = None
    if profile is not None:
        package = frame @ pose
        axis = package[:3, 2]
        local = anchor_plan - package[:3, 3]
        height = float(local @ axis)
        radial = local - height * axis
        if np.linalg.norm(radial) < .005:
            raise Rejected("cannot establish an upper contact normal from the RGB-D bottle")
        dz = .0015
        slope = (np.interp(height + dz, profile.z, profile.radius)
                 - np.interp(height - dz, profile.z, profile.radius)) / (2 * dz)
        normal = -radial / np.linalg.norm(radial) + slope * axis
        normal /= np.linalg.norm(normal)
        palm_link = next(j for j in hold.robot.get_links() if j.name == "gripper_link")
        palm_samples = shaped_link_corners(palm_link)
        upper = (palm_samples, normal, tangent_penetration(palm_samples, old_palm, anchor_plan, normal))
        selected = []
        seen = set()
        for i in range(len(candidates) - 1, -1, -1):
            h = candidates[i]["axial_height_m"]
            if h not in seen:
                seen.add(h)
                selected.append(i)
            if len(selected) == 3:
                break
    else:
        selected = sorted({0, len(candidates) // 2, len(candidates) - 1})
    for site_index in selected:
        site = (frame @ np.r_[candidates[site_index]["point_shelf_m"], 1.])[:3]
        inward = frame[:3, :3] @ np.asarray(candidates[site_index]["inward_shelf"])
        required = float(np.linalg.norm(site - anchor_plan))
        for opening in (.026, .044):
            q = saved.copy()
            q[checker.jaws] = opening
            fk.compute_forward_kinematics(q)
            to_local = np.linalg.inv(fk.get_link_pose(robot.move_group_link_id).to_transformation_matrix())
            point_sets = {}
            for name, samples_link in fingers.items():
                link_pose = to_local @ fk.get_link_pose(fk.get_link_names().index(name)).to_transformation_matrix()
                points = samples_link @ link_pose[:3, :3].T + link_pose[:3, 3]
                error = abs(np.linalg.norm(points - anchor_local, axis=1) - required)
                opt = int(np.argmin(error))
                point_sets[name] = (points, error, opt)
            for name, (points, errors, opt) in point_sets.items():
                if errors[opt] > .008:
                    rows.append(dict(site=site_index, finger=name, opening_m=opening,
                                     status="no_length_matched_box_sample", mismatch_m=float(errors[opt])))
                    continue
                finger_pair = tuple(sorted((checker.label, name)))
                if tangent:
                    wrists = [(i, spin, pen, wrist) for _, _, i, spin, pen, wrist in
                              ranked_wrist_seeds(old_palm, anchor_plan, points, site, inward, errors, upper)]
                else:
                    wrists = [(opt, spin, None, rigid_anchor_goal(old_palm, anchor_plan, points[opt], site, spin))
                              for spin in (-15., 0., 15.)]
                for i, spin, penetration, goal in wrists:
                    rec = dict(site=site_index, finger=name, opening_m=opening, spin_deg=spin,
                               mismatch_m=float(errors[i]), tangent_seed_penetration_m=penetration)
                    rows.append(rec)
                    target = mplib.Pose(p=goal[:3, 3], q=Rotation.from_matrix(goal[:3, :3]).as_quat()[[3, 0, 1, 2]])
                    checker.place(pose, q)
                    acm.set_entry(*pair, True)
                    acm.set_entry(*finger_pair, True)
                    try:
                        status, soln = robot.IK(target, q.copy(), mask, n_init_qpos=3, return_closest=True)
                    finally:
                        acm.set_entry(*pair, False)
                        acm.set_entry(*finger_pair, False)
                    if status != "Success":
                        rec["status"] = str(status)
                        continue
                    try:
                        require_arm_frames(checker, soln[checker.indices], soln[None, checker.indices], rec)
                    except Rejected as e:
                        rec["status"] = str(e)
                        continue
                    judged = []
                    for hypothesis, cap in variants:
                        checker.place(hypothesis, soln)
                        hits = contact_depths(checker.world)
                        judged.append([{"pair": k, "depth_m": v} for k, v in sorted(hits.items())])
                        if (set(hits) != {pair, finger_pair} or not 0. < hits[pair] <= cap
                                or not 0. < hits[finger_pair] <= .0004):
                            break
                        if tangent:
                            expected_site = site + frame[:3, :3] @ (hypothesis[:3, 3] - pose[:3, 3])
                            witnesses, correct = verify_low_contact(checker, finger_pair, expected_site, inward)
                            rec.setdefault("low_point_witnesses", []).append(witnesses)
                            if not correct:
                                break
                    else:
                        survivors.append(dict(site=site_index, arm_rad=soln[checker.indices].tolist(),
                                              opening_m=opening, finger=name, contacts=judged))
                        rec["status"] = "two_contact_geometry"
                    rec.setdefault("status", "contact_envelope_rejected")
                    rec["contacts"] = judged
    checker.place(pose, saved)
    receipt = dict(scope="sampled terminal postures only, not a swept path or control recipe",
                   upper_tangent_ranked=upper is not None, checked=len(rows),
                   successful_dual_contact_geometry=survivors, attempts=rows)
    (out / "low_guide_terminal_ik.json").write_text(json.dumps(receipt, allow_nan=False) + "\n", encoding="utf-8")
    return dict(checked=len(rows), survivors=len(survivors))


def tool_span(hold, checker):
    names = ("gripper_link", "l_gripper_finger_link", "r_gripper_finger_link")
    local = {link.name: shaped_link_corners(link) for link in hold.robot.get_links() if link.name in names}
    fk = checker.pp.pinocchio_model
    indices = {name: fk.get_link_names().index(name) for name in names}
    boxes = []
    # Each jaw is prismatic. Bounding the two independent endpoints also covers coupled operation.
    for opening in (.020, .035, .050):
        q = checker.start.copy()
        q[checker.jaws] = opening
        fk.compute_forward_kinematics(q)
        into_palm = np.linalg.inv(fk.get_link_pose(indices[names[0]]).to_transformation_matrix())
        poses = {name: into_palm @ fk.get_link_pose(i).to_transformation_matrix() for name, i in indices.items()}
        boxes.append({name: local[name] @ poses[name][:3, :3].T + poses[name][:3, 3] for name in names})
    return {name: max(span_upper(b[names[0]], b[name]) for b in boxes) for name in names[1:]}


def probe(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, screen,
          published, try_endpoints, tangent, inward_stage):
    frame = matrix(shelf)
    inverse = np.linalg.inv(frame)
    change, _, _ = detect(before, sensor_views(settled, inverse), nominal, search, model)
    fit = change.get("catalog_pose")
    if fit is None:
        raise Rejected("no current RGB-D pose for the original disturbed bottle")
    prefix_commands = 0
    if inward_stage:
        from full_shelf_inward_support import probe_inward_roll
        from full_shelf_supported_pivot import test_pivot

        cell = cell_from_verified_shelf(published, nominal)
        initial_checker = SharedExitCheck(hold.env, target, frame, planner)
        hold.shelf_arm_frames = ShelfArmFrames(initial_checker, cell)
        pivot = test_pivot(hold, shelf, target, before, settled, nominal, search, model, out,
                           planner=planner, execute=True, max_corrections=14, precise_righting=True)
        prefix_commands = pivot.get("arm_commands", 0)
        if pivot["status"] != "visual_upright_candidate_requires_supported_release":
            return dict(status="inward_stage_prefix_not_reproduced", prior=pivot, arm_commands=prefix_commands)
        roll = probe_inward_roll(hold, shelf, target, before, nominal, search, model, out,
                                 fit=pivot["steps"][-1]["observation"]["catalog_pose"], planner=planner,
                                 result=dict(prior=pivot), roll_steps=9, deck_mesh=None, normal_rest=False)
        steps = roll.get("inward_roll_steps", [])
        prefix_commands += sum(s.get("motion", {}).get("arm_commands", 0) for s in steps)
        if (roll["status"] != "inward_roll_supported_only" or not steps
                or not steps[-1]["motion"]["still_supported_by_arm"]):
            return dict(status="inward_stage_prefix_not_reproduced", arm_commands=prefix_commands, prefix_result=roll)
        fit = steps[-1]["observation"]["catalog_pose"]
    pose = visual_matrix(fit)
    checker = SharedExitCheck(hold.env, target, frame, planner)
    anchor = catalog_palm_anchor(checker, pose, tuple(sorted((checker.label, "gripper_link"))))
    into_shelf = np.linalg.inv(checker.scene.plan_from_slot)
    anchor = (into_shelf @ np.r_[anchor, 1.])[:3]
    _, physical = physical_palm_contact(hold.env, target, inverse, pose)
    if not physical:
        raise Rejected("the original loaded palm support was not reproduced")
    current_tilt = float(np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.))))
    source = screen["states"]["inward_with_existing_support" if inward_stage else "disturbed"]
    if (abs(current_tilt - source["tilt_deg"]) > .10
            or np.linalg.norm(pose[:3, 3] - source["rgbd_origin_shelf_m"]) > .001):
        raise Rejected("RGB-D readback differs from the low guide screen")
    spans = tool_span(hold, checker)
    matches = []
    for point in source["low_candidates"]:
        site = np.asarray(point["point_shelf_m"])
        separation = min([float(np.linalg.norm(site - anchor)), *(
            float(np.linalg.norm(site - row["shelf_m"])) for row in physical)])
        # The 4 mm reserve deliberately favors the simultaneous-handoff hypothesis.
        remaining = [name for name, upper in spans.items() if separation - .004 <= upper]
        matches.append(dict(axial_height_m=point["axial_height_m"], point_shelf_m=site.tolist(),
                            distance_to_current_palm_m=separation, not_excluded_fingers=remaining))
    trial = dict(status="current_palm_to_low_guide_span_audited", arm_commands=prefix_commands,
                new_transfer_arm_commands=0, closure_commands=0, inward_stage=inward_stage,
                visual_tilt_deg=current_tilt, contact_patch_shelf_m=anchor.tolist(),
                physical_patch_witnesses=physical, conservative_tool_spans_m=spans, candidates=matches,
                candidates_not_excluded=sum(bool(r["not_excluded_fingers"]) for r in matches),
                notes="Span is necessary, not an IK or safe path test. It excludes preserving the current patch only.")
    if try_endpoints and trial["candidates_not_excluded"]:
        checker.shelf_arm_frames = ShelfArmFrames(checker, cell_from_verified_shelf(published, nominal))
        try:
            trial["endpoint_screen"] = endpoint_screen(hold, checker, pose, (checker.scene.plan_from_slot
                                                       @ np.r_[anchor, 1.])[:3], source["low_candidates"], out,
                                                       tangent=tangent, profile=model if inward_stage else None)
        except Rejected as exc:
            trial["endpoint_screen"] = dict(admitted=False, reason=str(exc))
    return trial


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "planner", "aligned-stations", "screen", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--screen-sha256", required=True)
    p.add_argument("--endpoints", action="store_true")
    p.add_argument("--tangent-endpoints", action="store_true")
    p.add_argument("--inward-stage", action="store_true")
    a = p.parse_args()
    if a.inward_stage and not a.tangent_endpoints:
        p.error("the guarded inward prefix is only for the dual-tangent endpoint screen")
    screen = json.loads(checked(a.screen, a.screen_sha256))
    stations = a.aligned_stations.resolve(strict=True)
    checked(stations, ALIGNMENT_SHA256)
    root = a.root.resolve(strict=True)
    published = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", "GenericRedWineBottle", True, "nudge",
        scan=partial(probe, planner=a.planner.resolve(strict=True), screen=screen,
                     published=published, try_endpoints=a.endpoints or a.tangent_endpoints,
                     tangent=a.tangent_endpoints, inward_stage=a.inward_stage),
        published_shelf=published,
        aligned_stations=(stations, ALIGNMENT_SHA256))
