"""Extend the existing wine-bottle hover recipe with a virtual landing and release."""

import argparse
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from carry_check import FINGERS, contact_depths, verify_sweep
from dataset_station import as_array
from full_shelf_recovery_probe import matrix
from full_shelf_recipe_close96 import solve_palm_translation
from full_shelf_visual_probe import run
from recovery import Rejected
from screen_roll_release96 import near_upright_settling_samples, opening_commands, outward_retreat_ik
from shared_exit import SharedExitCheck
from wine_deck_support29 import footprint


def candidate_floor_heights(hover, deck_z, mesh, *, seek_support=False, shallow=False, fine_seat=False):
    low = float((mesh.vertices @ hover[2, :3] + hover[2, 3]).min())
    travel = low - deck_z
    if not .002 <= travel <= .006:
        raise Rejected("archived hover is not within the verified short set-down range")
    if fine_seat:
        if not seek_support or shallow:
            raise Rejected("fine seating needs an independent support search")
        # Bracket the transient support and first rejected mesh sweep.
        candidates=travel+np.array([.00005,.0000375,.00003125,.000025])
        return travel,candidates[candidates<=.006]
    if seek_support:
        # The drive stops on the first contact. Do not choose a hovering endpoint.
        candidates = travel + np.array([.00005 if shallow else .00015, 0.])
        return travel, candidates[candidates <= .006]
    return travel, (travel - np.array([.00015, .0, -.00015]))


def measured_deck(views, xy, expected):
    """Estimate a horizontal shelf from two distinct head depth images."""
    rows, centers = [], []
    for name in ("head", "right_head"):
        if name not in views:
            raise Rejected("missing head view of shelf")
        z, _, k, camera = views[name]
        centers.append(camera[:3, 3])
        y, x = np.where(np.isfinite(z) & (z > .08))
        points = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(k).T
        points *= z[y, x, None] + .0005
        points = points @ camera[:3, :3].T + camera[:3, 3]
        local = points - np.r_[xy, expected]
        roi = local[(abs(local[:, 0]) < .25) & (local[:, 1] > -.02)
                    & (local[:, 1] < .27) & (abs(local[:, 2]) < .01)
                    & (np.linalg.norm(local[:, :2], axis=1) > .04)]
        if len(roi) < 50:
            raise Rejected("insufficient visible shelf")
        near = roi[abs(roi[:, 2]-np.median(roi[:, 2])) <= .0005]
        if (len(near) < max(.7*len(roi), 50) or np.ptp(near[:, 0]) < .15
                or np.ptp(near[:, 1]) < .05):
            raise Rejected("shelf depth samples too scattered or narrow")
        slope, _, rank, _ = np.linalg.lstsq(np.c_[near[:, :2], np.ones(len(near))], near[:, 2], rcond=None)
        if rank != 3 or not np.linalg.norm(slope[:2]) < .003 or not abs(slope[2]) <= .0003:
            raise Rejected("shelf fitted plane outside station calibration")
        rows.append(dict(camera=name, points=len(near), z_m=float(slope[2]+expected)))
    if not np.linalg.norm(centers[0]-centers[1]) > .02 or not abs(rows[0]["z_m"]-rows[1]["z_m"]) <= .0002:
        raise Rejected("shelf views not independent or inconsistent")
    return rows


def release_floor_gate(pose, mesh, front_y, deck_z):
    h = float(mesh.bounds[1][2])
    centers = np.c_[np.zeros((5, 2)), np.linspace(.28, .60, 5) * h]
    support = footprint(mesh, pose, front_y, deck_z, .001, centers)
    margins = support.get("com_margin_m", [])
    if (pose[2, 2] < np.cos(np.deg2rad(.25)) or not margins or any(m is None or m < .002 for m in margins)
            or not abs(support["lowest_deck_relative_m"]) <= .0004):
        raise Rejected("candidate bottle landing does not have the required load-bearing footprint")
    return support


def pad_start(label, bilateral):
    # A live bilateral grasp can straddle a small gap in the fitted mesh.
    # The first sampled contact set replaces this allowance immediately.
    if not bilateral:
        return None
    return {tuple(sorted((finger, label))): .003 for finger in FINGERS}


def separating_pad_load(previous, hits, label):
    sides = {tuple(sorted((finger, label))) for finger in FINGERS}
    for pair, depth in hits.items():
        if (pair not in sides or not np.isfinite(depth) or not 0. <= depth <= .003
                or previous is not None and (pair not in previous or depth > previous[pair] + .0001)):
            raise Rejected("opening adds, deepens, or regains a contact")
    if previous is None:
        if set(hits) != sides:
            raise Rejected("grounded release does not begin from checked bilateral contact")
        return hits.copy()
    return {pair: min(previous[pair], depth) for pair, depth in hits.items()}


def pad_follow_scan(checker, prior, model, mesh, deck_z, open_jaws):
    """Offline sensitivity only: project each object shift onto the prismatic axes."""
    row = prior["live_landing"]["attempts"][1]
    base = np.asarray(row["landing_pose_shelf"])
    q = checker.start.copy()
    q[checker.indices] = row["lowering_arm_rad"][-1]
    q[checker.jaws] = prior["live_hover_jaws_m"]
    axes = pad_axes(checker, q)
    return follow_variants(checker, base, q, axes, model, mesh, deck_z, open_jaws)


def pad_axes(checker, q):
    fk = checker.pp.pinocchio_model
    def pads(state):
        fk.compute_forward_kinematics(state)
        return np.array([fk.get_link_pose(fk.get_link_names().index(name)).to_transformation_matrix()[:3,3]
                         for name in FINGERS])
    wider = q.copy()
    wider[checker.jaws] += .001
    axes = (pads(wider) - pads(q)) @ checker.scene.plan_from_slot[:3,:3] / .001
    fk.compute_forward_kinematics(q)
    if not np.isfinite(axes).all() or np.max(abs(np.linalg.norm(axes, axis=1) - 1)) > .001 or np.linalg.norm(axes.sum(axis=0)) > .001:
        raise Rejected("pad FK does not give opposed unit axes")
    return axes


def follow_variants(checker, base, q, axes, model, mesh, deck_z, open_jaws):
    opened = q.copy()
    opened[checker.jaws] = open_jaws
    checker.place(base, opened)
    retreat = outward_retreat_ik(checker, base, opened, distance_m=.025)
    from shelf_arm_frames import require_arm_frames
    audit = dict(axes=axes.tolist(), variants=[], simulated_commands=0)
    require_arm_frames(checker, opened[checker.indices], retreat, audit)
    for dx, dy in ((0,0), (-1,0), (1,0), (0,-1), (0,1)):
        delta = np.array([dx,dy,0]) * .001
        variant = base.copy()
        variant[:3,3] += delta
        shifted = q.copy()
        shifted[checker.jaws] += axes @ delta
        paths = [near_upright_settling_samples(variant, model.support_points(96))]
        screened = screen_deck_release(checker, shifted, paths, open_jaws, retreat, mesh,
                                       -.25117233395576477, deck_z)
        audit["variants"].append(dict(offset_mm=[dx,dy], jaws_m=shifted[checker.jaws].tolist(),
                                      status=screened["status"], reason=screened.get("reason"),
                                      checks=screened["hypotheses"]))
    return audit


def home_from_views(before, nominal, model, *, return_bounds=False, placement=False):
    from short_bottle_upright_audit import compare_upright
    readback = compare_upright(before, before, nominal, model)
    points = [row["pre"]["origin_m"][:2] for row in readback["views"].values() if "pre" in row]
    xy = np.asarray(points)
    if (len(points) < 2 or not np.isfinite(xy).all() or np.max(np.ptp(xy,axis=0)) > .001
            or np.max(abs(xy[:,0]-nominal[:,0].mean())) > .002):
        raise Rejected("insufficient agreement on the original slot")
    if placement:
        from recovery_acceptance import placement_bounds
        return placement_bounds(np.median(xy, axis=0))
    # Keep the observation band separate for calibrated motion planning.
    if return_bounds:
        center = nominal[:,0].mean()
        if np.ptp(xy[:,1]) < 1e-8:
            raise Rejected("original depth observations do not span a measurable band")
        return [[center-.002,center+.002], [float(xy[:,1].min()),float(xy[:,1].max())]]
    return np.array([np.median(xy[:,0]), xy[:,1].min()])


def home_geometry_audit(checker, pose, home, yaw_deg):
    """Offline collision witnesses only; never feed obstacle poses to the controller."""
    scene = checker.scene
    nearby = {}
    for name, obj in scene.obstacles:
        if "YogurtDrinkBottle" in name:
            slot = np.linalg.solve(scene.plan_from_slot, obj.pose.to_transformation_matrix())
            if np.linalg.norm(slot[:3,3]-pose[:3,3]) < .25:
                nearby[name] = slot.tolist()
    rows = []
    for yaw in dict.fromkeys([yaw_deg, 0, -8, 16, -16, 24, -24]):
        point = pose.copy()
        point[:3,:3] = Rotation.from_euler("z",yaw,degrees=True).as_matrix() @ pose[:3,:3]
        point[:2,3] = home
        for dy in (0, .001):
            point[1,3] = home[1] + dy
            rows.append(dict(yaw_deg=yaw, dy_m=dy, hits=scene.contacts(point)))
    return dict(nearby=nearby, endpoints=rows)


def require_home_endpoint(scene, pose, home, yaw_deg, audit):
    """Veto only: never select a waypoint or heading from simulator geometry."""
    endpoint = pose.copy()
    endpoint[:3,:3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix() @ pose[:3,:3]
    swept = audit["endpoint_checks"] = []
    for dx, dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
        endpoint[:2,3] = np.asarray(home) + .001*np.array([dx,dy])
        swept.append(dict(offset_mm=[dx,dy], hits=scene.contacts(endpoint)))
    if any(row["hits"] for row in swept):
        raise Rejected("current shelf blocks the home endpoint envelope")


def home_scan(checker, q, pose, home, yaw_deg, audit):
    """Move the held bottle about its vertical axis before sliding it in."""
    from shelf_arm_frames import require_arm_frames
    original = checker.start.copy()
    joint = checker.indices
    fk = checker.pp.pinocchio_model
    transform = checker.scene.plan_from_slot
    limits = np.asarray(checker.pp.joint_limits)[joint]
    def tip(state):
        fk.compute_forward_kinematics(state)
        return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    attachment = np.linalg.solve(transform @ pose, tip(q))
    shift = np.asarray(home)-pose[:2,3]
    if not (abs(shift[0]) <= .002 and 0 < shift[1] <= .015 and abs(yaw_deg) <= 30):
        raise Rejected("outside the bounded return segment")
    audit["geometry_audit_only"] = home_geometry_audit(checker, pose, home, yaw_deg)
    require_home_endpoint(checker.scene, pose, home, yaw_deg, audit)
    path = []
    try:
        checker.start = q.copy()
        turns = int(np.ceil(abs(yaw_deg)/.2))
        steps = int(np.ceil(np.linalg.norm(shift)/.0002))
        audit.update(turns=turns, steps=steps, yaw_deg=yaw_deg)
        for i in range(1,turns+steps+1):
            goal = pose.copy()
            goal[:3,:3] = Rotation.from_euler("z",yaw_deg*min(i,turns)/max(1,turns),degrees=True).as_matrix() @ pose[:3,:3]
            goal[:2,3] += shift * max(0,i-turns)/steps
            desired = transform @ goal @ attachment
            now = tip(checker.start)
            dr = Rotation.from_matrix(desired[:3,:3] @ now[:3,:3].T).as_rotvec()
            dq = solve_palm_translation(checker,desired[:3,3]-now[:3,3],joint_step_max=.02,delta_rotation=dr)
            checker.start[joint] += dq
            arm = checker.start[joint].copy()
            if not np.all((arm>=limits[:,0]) & (arm<=limits[:,1])):
                raise Rejected("home joint limits")
            path.append(arm)
        require_arm_frames(checker,q[joint],path,audit)
        for dx,dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
            variant = pose.copy()
            variant[:2,3] += np.array([dx,dy])*.001
            checker.place(variant,q,attach=True)
            for i,arm in enumerate(path):
                checker.world.set_qpos_all(arm)
                hits = contact_depths(checker.world)
                if (hits or i == len(path)-1) and dx == dy == 0:
                    actual_q = q.copy()
                    actual_q[joint] = arm
                    expected = np.linalg.solve(transform,tip(actual_q) @ np.linalg.inv(attachment))
                    body = checker.world.get_attached_object(checker.label)
                    proxy = np.linalg.solve(transform,body.get_global_pose().to_transformation_matrix())
                    audit["geometry_audit_only"].update(
                        sample=i+1, expected=expected.tolist(), proxy=proxy.tolist(),
                        delta_m=float(np.linalg.norm(expected[:3,3]-proxy[:3,3])),
                        independent_hits=checker.scene.contacts(expected))
                if hits:
                    audit.update(offset_mm=[dx,dy],first_block=i+1,
                                 progress_mm=float(shift[1]*1000*max(0,i+1-turns)/steps),
                                 hits=[dict(pair=k,depth_m=v) for k,v in hits.items()])
                    raise Rejected("blocked home approach")
        actual = np.linalg.solve(transform,tip(checker.start) @ np.linalg.inv(attachment))
        audit.update(status="home_path_screened", end=actual.tolist(), arm_rad=np.asarray(path).tolist())
        return actual,checker.start.copy()
    finally:
        checker.start = original
        checker.place(pose,q)


def home_drive_check(checker, q, pose, last, audit, dt):
    from full_shelf_recipe_close96 import return_commands
    from shelf_arm_frames import require_arm_frames
    start = q[checker.indices]
    bias = last - start
    if not np.max(abs(bias)) <= .005:
        raise Rejected("arm tracking unsettled at home path entry")
    path = return_commands(last, np.asarray(audit["arm_rad"])+bias, dt)
    limits = np.asarray(checker.pp.joint_limits)[checker.indices]
    for name, origin, route in (("drive",last,path), ("measured",start,path-bias)):
        record = audit[name] = dict(count=len(route))
        if not np.all((route >= limits[:,0]) & (route <= limits[:,1])):
            raise Rejected("home drive outside joint limits")
        require_arm_frames(checker,origin,route,record)
        initial = q.copy()
        initial[checker.indices] = origin
        for dx,dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
            variant = pose.copy()
            variant[:2,3] += np.array([dx,dy])*.001
            checker.place(variant,initial,attach=True)
            for i,arm in enumerate(route):
                checker.world.set_qpos_all(arm)
                hits = contact_depths(checker.world)
                if hits:
                    record.update(offset_mm=[dx,dy], sample=i,
                                  hits=[dict(pair=k, depth_m=v) for k,v in hits.items()])
                    raise Rejected("blocked home " + name + " sweep")
    return path


def inspect_hover_contacts(checker, prior):
    """Compare fixed measured jaws in the planning world; no simulator commands."""
    from scipy.spatial.transform import Rotation
    visual = np.asarray(prior["level"]["landing_fit"]["pose"])
    truth = np.asarray(prior["level"]["pose_audit_only"])
    state = checker.start.copy()
    state[checker.indices] = prior["live_hover_arm_rad"]
    state[checker.jaws] = prior["live_hover_jaws_m"]
    def contacts(pose, inward_mm=0.):
        q = state.copy()
        q[checker.jaws] -= inward_mm / 1000
        checker.place(pose, q)
        return [{"names": k, "depth_mm": 1000*v} for k,v in contact_depths(checker.world).items()]
    rotations = {}
    for angle in np.arange(0., 360., .5):
        pose = visual.copy()
        pose[:3,:3] = visual[:3,:3] @ Rotation.from_euler("z",angle,degrees=True).as_matrix()
        rotations[str(angle)] = {"measured": contacts(pose), "virtual_025": contacts(pose,.25)}
    return dict(visual=contacts(visual), audit_only=contacts(truth), rotations=rotations,
                inward_mm={str(i/100):contacts(visual,i/100) for i in range(0,51,5)})


def pad_snapshot_scan(checker, prior):
    """Measure virtual pad contact margins without stepping the simulator."""
    row = prior["live_landing"]["attempts"][1]
    pose = np.asarray(row["landing_pose_shelf"])
    q = checker.start.copy()
    q[checker.indices] = row["lowering_arm_rad"][-1]
    q[checker.jaws] = prior["live_hover_jaws_m"]
    results = []
    for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        variant = pose.copy()
        variant[:2, 3] += np.array([dx, dy]) * .001
        samples = []
        for closing in range(-15, 16):
            trial = q.copy()
            trial[checker.jaws] -= closing * .0001
            checker.place(variant, trial)
            hits = contact_depths(checker.world)
            item = dict(inward_mm=closing / 10, contacts=[dict(pair=k, depth_m=v) for k,v in hits.items()])
            try:
                separating_pad_load(None, hits, checker.label)
                item["bilateral"] = True
            except Rejected as exc:
                item.update(bilateral=False, reason=str(exc))
            samples.append(item)
        results.append(dict(offset_mm=[dx, dy], samples=samples))
    return dict(status="pad_geometry_only", task_success=False, simulated_commands=0, variants=results)


def audit_coupled_opening(checker, pose, measured, grip, stop, dt):
    """Offline only: distinguish real clearance from the inner pad contact bound."""
    from full_shelf_recipe_close96 import release_envelope
    state = np.asarray(measured, dtype=float).copy()
    jaws = state[checker.jaws]
    _, coupled, shifted = release_envelope(grip,jaws,[[jaws.mean()]*2,[stop]*2],dt)
    result = dict(simulated_commands=0, checks=[])
    try:
        for name, path in (("coupled",coupled), ("shifted",shifted)):
            for inner in (False, True):
                previous = None if inner else {
                    tuple(sorted((finger,checker.label))):.003 for finger in FINGERS}
                row = dict(mode=name, inner_boundary=inner, samples=0)
                result["checks"].append(row)
                for sample in path:
                    q = state.copy()
                    q[checker.jaws] = sample - (.00025 if inner else 0.)
                    if not np.all((q[checker.jaws] >= 0.) & (q[checker.jaws] <= .05)):
                        raise Rejected("virtual or measured opening outside jaw limits")
                    checker.place(pose,q)
                    hits = contact_depths(checker.world)
                    previous = separating_pad_load(previous,hits,checker.label)
                    row["samples"] += 1
                if previous:
                    raise Rejected("finger still touching after opening")
    except Rejected as exc:
        return dict(result,status="opening_audit_rejected",reason=str(exc))
    finally:
        checker.place(pose,state)
    return dict(result,status="opening_audit_clear")


def screen_deck_release(checker, lower, standing_paths, jaw_endpoint, retreat, mesh, front_y, deck_z,
                        *, fixed_error_sweep=False, live_bilateral=False):
    """A grounded upright bottle may separate from its two pads at different times."""
    opening = opening_commands(lower, jaw_endpoint, checker.jaws)
    report = dict(status="grounded_release_geometry_rejected", hypotheses=[], arm_commands=0)
    try:
        for i, variants in enumerate(standing_paths):
            row = dict(hypothesis=i, settling_poses=0, opening_samples_per_pose=len(opening))
            report["hypotheses"].append(row)
            for j, pose in enumerate(variants):
                release_floor_gate(pose, mesh, front_y, deck_z)
                # Independent scene misregistration tests collision only, never certifies a grasp.
                previous = pad_start(checker.label, fixed_error_sweep or live_bilateral)
                for tick, q in enumerate(opening):
                    checker.place(pose, q)
                    hits = contact_depths(checker.world)
                    try:
                        previous = separating_pad_load(previous, hits, checker.label)
                    except Rejected:
                        row.update(first_blocked_pose=j, first_blocked_sample=tick,
                                   contact_pairs=[dict(pair=pair, depth_m=depth) for pair, depth in hits.items()])
                        raise
                if previous:
                    raise Rejected("the grounded item is still in contact at full opening")
                verify_sweep(checker.world, lower[checker.indices], retreat, {})
                row["settling_poses"] += 1
    except Rejected as exc:
        return dict(report, reason=str(exc))
    status = "fixed_error_clearance_only" if fixed_error_sweep else "grounded_release_geometry_checked"
    return dict(report, status=status, opening_jaws_m=opening[:, checker.jaws].tolist())


def contact_conditioned_screen(checker, lower, paths, endpoint, retreat, mesh, front_y, deck_z, *,
                               audit_pad_envelope=False, live_bilateral=False):
    if live_bilateral and audit_pad_envelope:
        raise Rejected("live contact and virtual pad audit are mutually exclusive")
    axes = pad_axes(checker, lower)
    records = []
    nominal = None
    offsets = np.array([[0,0],[-1,0],[1,0],[0,-1],[0,1]]) * .001
    for i, (poses, offset) in enumerate(zip(paths, offsets, strict=True)):
        delta = poses[0,:3,3] - paths[0][0,:3,3]
        if not np.allclose(delta, np.r_[offset, 0.], atol=1e-8, rtol=0.) or len(poses) != 5:
            raise Rejected("missing or reordered release robustness poses")
        start = lower.copy()
        start[checker.jaws] += axes @ delta
        if audit_pad_envelope:
            # Conservative inner pad boundary for contact; clearance still uses the measured jaws.
            start[checker.jaws] -= .00025
        if np.min(start[checker.jaws]) <= 0 or np.max(abs(axes @ delta)) > .001001:
            raise Rejected("pad follow outside the checked travel")
        for fixed in ([False, True] if i or audit_pad_envelope else [False]):
            result = screen_deck_release(checker, lower if fixed else start, [poses], endpoint,
                                         retreat, mesh, front_y, deck_z, fixed_error_sweep=fixed,
                                         **({"live_bilateral": True} if live_bilateral else {}))
            records.append(dict(index=i, fixed_error=fixed, checks=result["hypotheses"], status=result["status"]))
            expected = "fixed_error_clearance_only" if fixed else "grounded_release_geometry_checked"
            if result["status"] != expected:
                return dict(result, variants=records)
            if not i:
                nominal = result
    if audit_pad_envelope:
        # The expanded boundary must never be returned as an actuator command.
        return dict(status="pad_envelope_audit_passed",variants=records,axes=axes.tolist())
    return dict(nominal, variants=records, axes=axes.tolist(),live_bilateral=bool(live_bilateral))


def tonic_split_opening(label,opened,held,*,width=.0445):
    if ("DRINKS_SODA.TonicWaterCan:0:1:6:0" not in label
            or not np.allclose(opened,.04571161,rtol=0,atol=.000015)
            or width not in (.0445,.045) or not np.all(np.asarray(held)<width)):
        raise Rejected("unmatched seated tonic opening")
    return np.full(2,width)


def dry_landing(checker, visual_pose, closed, hover, hover_q, model, mesh, deck_z, front_y, *,
                diagonal_retreat=False, open_reference=None, contact_conditioned=False, seek_support=False,
                audit_pad_envelope=False, full_exit=False, live_bilateral=False, split_exit=False, fine_seat=False,
                precheck_drop=None, rest_fine_preview=False):
    if rest_fine_preview and (not (full_exit and contact_conditioned and seek_support and callable(precheck_drop))
                              or live_bilateral or split_exit or fine_seat or audit_pad_envelope):
        raise Rejected("rest preview needs strict pad checks, both descent paths and full exit")
    if fine_seat and not (live_bilateral and full_exit and contact_conditioned):
        raise Rejected("fine seating requires bilateral grasp and full exit")
    if split_exit and not full_exit:
        raise Rejected("split retreat requires full clearance")
    if live_bilateral and (not contact_conditioned or audit_pad_envelope):
        raise Rejected("measured grasp requires contact-conditioned measured sweep")
    if audit_pad_envelope and not contact_conditioned:
        raise ValueError("envelope audit requires independent measured clearance")
    report = dict(status="wine_landing_geometry_rejected", arm_commands=0, closure_commands=0, release_commands=0,
                  attempts=[])
    joint = checker.indices
    model_fk = checker.pp.pinocchio_model

    def fk(q):
        model_fk.compute_forward_kinematics(q)
        return model_fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    turn = checker.scene.plan_from_slot
    payload_to_tip = np.linalg.solve(turn @ visual_pose, fk(closed))
    projected_hover = np.linalg.solve(turn, fk(hover_q) @ np.linalg.inv(payload_to_tip))
    error = np.linalg.norm(projected_hover[:3, 3] - hover[:3, 3])
    angle = Rotation.from_matrix(hover[:3, :3].T @ projected_hover[:3, :3]).magnitude()
    report["hover_readback"] = dict(position_error_m=float(error), angle_error_deg=float(np.rad2deg(angle)))
    if error > .0005 or angle > np.deg2rad(.5):
        return dict(report, reason="archived terminal arm no longer matches the hover")
    nominal_drop, trials = candidate_floor_heights(hover, deck_z, mesh, seek_support=seek_support,
                                                  shallow=split_exit,fine_seat=fine_seat or rest_fine_preview)
    report["nominal_drop_m"] = float(nominal_drop)
    measured = checker.start.copy()
    open_jaws = measured[checker.jaws] if open_reference is None else np.asarray(open_reference, dtype=float)
    if (open_jaws.shape != (2,) or not np.isfinite(open_jaws).all()
            or np.any(open_jaws <= hover_q[checker.jaws]) or np.max(open_jaws) > .05
            or abs(open_jaws[0]-open_jaws[1]) > .000015):
        raise Rejected("invalid open-jaw reference for landing")
    if split_exit:
        import os
        option=os.environ.get("CONTACT_TONIC_CENTER_OPEN")
        if option in ("1","45mm"):
            report["original_opening_m"]=open_jaws.tolist()
            open_jaws=tonic_split_opening(checker.label,open_jaws,hover_q[checker.jaws],
                                         width=.045 if option=="45mm" else .0445)
            report["split_opening_m"]=open_jaws.tolist()
    actives = checker.b.agent.robot.get_active_joints()[4:]
    limits = np.asarray([as_array(actives[i].get_limits())[0] for i in joint])
    for drop in trials:
        row = dict(drop_m=float(drop), status="landing_rejected", verified_down_segments=0)
        report["attempts"].append(row)
        try:
            checker.place(projected_hover, hover_q, attach=True)
            if checker.world.check_collision():
                raise Rejected("closed hover conflicts with surrounding stock")
            landing = projected_hover.copy()
            landing[2, 3] -= drop
            row["footprint"] = release_floor_gate(landing, mesh, front_y, deck_z)
            prev = hover_q.copy()
            arm_path = []
            allowed = {tuple(sorted((name, checker.label))) for name, _ in checker.scene.obstacles
                       if "mixed_shelf" in name}
            for dz in np.linspace(0., drop, int(np.ceil(drop / .00025)) + 1)[1:]:
                desired = projected_hover.copy()
                desired[2, 3] -= dz
                tcp = turn @ desired @ payload_to_tip
                palm = fk(prev)
                rotation = Rotation.from_matrix(tcp[:3, :3] @ palm[:3, :3].T).as_rotvec()
                checker.start = prev.copy()
                nxt = prev.copy()
                nxt[joint] += solve_palm_translation(checker, tcp[:3, 3] - palm[:3, 3], joint_step_max=.028,
                                                       delta_rotation=rotation)
                if np.any(nxt[joint] < limits[:, 0]) or np.any(nxt[joint] > limits[:, 1]):
                    raise Rejected("lowering leaves an active-joint limit")
                for sample in np.linspace(prev, nxt, 5)[1:]:
                    checker.world.set_qpos_all(sample[joint])
                    hits = contact_depths(checker.world)
                    if any(pair not in allowed or depth > .0004 for pair, depth in hits.items()):
                        row["collision"] = [dict(pair=pair, depth_m=d) for pair, d in hits.items()]
                        raise Rejected("lowering touches something other than the shallow deck support")
                prev = nxt.copy()
                arm_path.append(nxt[joint].tolist())
                row["verified_down_segments"] += 1
            actual = np.linalg.solve(turn, fk(prev) @ np.linalg.inv(payload_to_tip))
            if getattr(checker, "shelf_arm_frames", None) is not None:
                from shelf_arm_frames import require_arm_frames

                require_arm_frames(checker, hover_q[joint], arm_path, row.setdefault("lowering_arm_constraints", {}))
            row["footprint_actual_fk"] = release_floor_gate(actual, mesh, front_y, deck_z)
            row["landing_pose_shelf"] = actual.tolist()
            row["lowering_arm_rad"] = arm_path
            if (fine_seat or rest_fine_preview) and precheck_drop is not None:
                checker.start=measured.copy()
                precheck_drop(row)
            opened = prev.copy()
            opened[checker.jaws] = open_jaws
            uncertainty = []
            for dx, dy in ((0., 0.), (-.001, 0.), (.001, 0.), (0., -.001), (0., .001)):
                variant = actual.copy()
                variant[:2, 3] += [dx, dy]
                release_floor_gate(variant, mesh, front_y, deck_z)
                uncertainty.append(near_upright_settling_samples(variant, model.support_points(96)))
            routes = ((0., 0., 0.), (0., .004, 0.), (-.004, 0., 0.), (-.004, .004, 0.), (.004, .004, 0.),
                      (.004, .004, -8.), (.004, .004, 8.), (0., .004, -8.), (0., .004, 8.)) if diagonal_retreat else (
                          (0., 0., 0.),)
            if full_exit:
                offsets=(-.005,-.006) if split_exit else (0.,-.004,.004,-.006,.006)
                routes=[(x,0.,0.) for x in offsets]
            row["retreat_candidates"] = []
            for lateral, lift, yaw in routes:
                trial = dict(lateral_m=lateral, lift_m=lift, yaw_deg=yaw)
                row["retreat_candidates"].append(trial)
                try:
                    if full_exit:
                        from screen_roll_release96 import full_outward_ik
                        trial["split"]=split_exit
                        retreat=full_outward_ik(checker,actual,opened,lateral,trial.setdefault("checks",[]),
                                                split=split_exit)
                    else:
                        retreat = outward_retreat_ik(checker, actual, opened, distance_m=.025,
                                                     lateral_m=lateral, lift_m=lift, yaw_deg=yaw)
                    if getattr(checker, "shelf_arm_frames", None) is not None:
                        require_arm_frames(checker, opened[joint], retreat, trial)
                except Rejected as exc:
                    trial["reason"] = str(exc)
                    row["reason"] = str(exc)
                    continue
                screen = contact_conditioned_screen if contact_conditioned else screen_deck_release
                options = {"audit_pad_envelope": True} if audit_pad_envelope else {}
                if live_bilateral:
                    options["live_bilateral"] = True
                release = screen(checker, prev, uncertainty, opened[checker.jaws], retreat, mesh, front_y, deck_z, **options)
                trial.update(release_status=release["status"], release_reason=release.get("reason"))
                row.update(release=release, status=release["status"])
                if release["status"] == "pad_envelope_audit_passed":
                    return dict(report,status="pad_envelope_audit_passed")
                if release["status"] == "grounded_release_geometry_checked":
                    row.pop("reason", None)
                    row["retreat_arm_rad"] = retreat.tolist()
                    return dict(report, status="wine_landing_and_open_retreat_geometry_checked")
        except Rejected as exc:
            row["reason"] = str(exc)
        finally:
            checker.start = measured.copy()
            checker.place(visual_pose, measured)
    return report


def scan(hold, shelf, target, before, obs, nominal, search, model, out, *, planner, source, recipe, candidate, asset,
         front_y):
    import trimesh
    from cherry_oblique_archive29 import verify_static_views

    verify_static_views(out / "disturbed_080.npz", source / "disturbed_080.npz")
    checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
    if not np.allclose(checker.start[checker.indices], recipe["measured_start_arm_rad"], atol=.00015, rtol=0.):
        raise Rejected("current measured station does not match the archived wine recipe")
    carry = candidate["carry_preview"]
    closed, hover_q = checker.start.copy(), checker.start.copy()
    closed[checker.jaws] = carry["start_closed_jaws_m"]
    closed[checker.indices] = candidate["approach"]["arm_path_rad"][-1]
    hover_q[checker.jaws] = closed[checker.jaws]
    hover_q[checker.indices] = carry["arm_path_rad"][-1]
    mesh = trimesh.load(asset, force="scene").to_mesh()
    mesh.apply_translation([0., 0., -mesh.bounds[0, 2]])
    return dry_landing(checker, np.asarray(recipe["visual_pose_shelf"]), closed,
                       np.asarray(carry["hover_pose_shelf"]), hover_q, model, mesh, nominal[0, 2] + .004, front_y)


def main():
    from full_shelf_wine_physical import checked_wine_recipe

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out", "recipe", "aligned-stations", "planner"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--recipe-sha256", required=True)
    a = p.parse_args()
    root = a.root.resolve(strict=True)
    data, recipe, _, candidate = checked_wine_recipe(a.recipe, a.recipe_sha256)
    digest = sha256(a.aligned_stations.read_bytes()).hexdigest()
    if digest != data["aligned_stations_sha256"]:
        p.error("measured station calibration differs")
    asset = Path(data["catalog_source"]["path"])
    if sha256(asset.read_bytes()).hexdigest() != "e2ef6973f97b99ec892e6b623688bd3e1fbe08f8a2142778c5d67cd8f1f1a88d":
        p.error("wine catalog asset differs")
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json", a.out, "cuda:0",
        "GenericRedWineBottle", True, "nudge",
        scan=partial(scan, planner=a.planner, source=a.recipe.parent / "GenericRedWineBottle_nudge",
                     recipe=recipe, candidate=candidate, asset=asset, front_y=-.25117233395576477),
        published_shelf=Path(data["published_shelf"]), aligned_stations=(a.aligned_stations, digest))


if __name__ == "__main__":
    main()
