"""Check the jaw release window of a supported near-upright roll, without commands."""

import numpy as np
from scipy.spatial.transform import Rotation

from carry_check import FINGERS, contact_depths, verify_sweep
from recovery import Rejected


def gravity_lever_m(pose, surface, height, *, highest_com_fraction=.65):
    """Return the restoring lever with a conservative catalog CoM hypothesis."""
    horizontal = pose[:2, 2]
    norm = np.linalg.norm(horizontal)
    if norm < 1e-8:
        raise Rejected("release lever requires an observable tilt direction")
    lean = horizontal / norm
    points = surface @ pose[:3, :3].T + pose[:3, 3]
    support = points[points[:, 2] <= points[:, 2].min() + .0005, :2]
    center = pose[:2, 3] + highest_com_fraction * height * horizontal
    return float((support @ lean).min() - center @ lean)


def opening_commands(closed, open_jaws, indices):
    travel = np.asarray(open_jaws) - closed[indices]
    if np.any(travel <= 0.) or not np.isfinite(travel).all():
        raise Rejected("release is not an opening from the checked jaw width")
    samples = 1 + int(np.ceil(np.max(travel) / .0002))
    result = np.repeat(closed[None], samples, axis=0)
    result[:, indices] += np.linspace(0., 1., samples)[:, None] * travel
    return result


def screen_open_roll(checker, lower, trajectories, opened_jaws, *, hypotheses=None, progress=None):
    """Replay opening and all subsequent settling poses with the arm held fixed."""
    commands = opening_commands(lower, opened_jaws, checker.jaws)
    report = dict(status="roll_release_geometry_rejected", hypotheses=[], arm_commands=0)
    try:
        for key in (0., -.001, .001) if hypotheses is None else hypotheses:
            poses = trajectories[key]
            row = dict(opening_samples=0, settling_probes=0)
            row.update({"initial_lateral_m" if hypotheses is None else "hypothesis": key})
            report["hypotheses"].append(row)
            peak = {}
            first_free = None
            for step, q in enumerate(commands):
                checker.place(poses[0], q)
                hits = contact_depths(checker.world)
                fingers = set()
                for pair, depth in hits.items():
                    finger = next((x for x in pair if x in FINGERS), None)
                    if checker.label not in pair or finger is None:
                        raise Rejected(f"opening introduces arm contact with {pair}")
                    if (depth > .003 or depth > peak.get(pair, .003 if step == 0 else -1.) + .0001):
                        raise Rejected("opening adds or deepens a target jaw contact")
                    fingers.add(finger)
                if step == 0 and fingers != set(FINGERS):
                    raise Rejected("release does not start with both fingers in contact")
                peak = hits
                row["opening_samples"] += 1
                if fingers == set(FINGERS):
                    continue
                if first_free is None:
                    first_free = step
                    row["first_release_sample"] = step
                # Gravity can start to move the can as soon as one side lets go.
                for i, pose in enumerate(poses[1:], 1):
                    checker.place(pose, q)
                    after = contact_depths(checker.world)
                    if after:
                        row.update(blocked_settling_pose=i, blocked_open_step=step,
                                   blocking_pairs=[dict(pair=pair, depth_m=depth) for pair, depth in after.items()])
                        raise Rejected("can or arm remains in contact during the free settling sweep")
                    row["settling_probes"] += 1
            if first_free is None or peak:
                raise Rejected("no fully open, contact-free release state")
            if progress is not None and len(report["hypotheses"]) % 8 == 0:
                progress(dict(report, status="checking_roll_release_geometry"))
    except Rejected as exc:
        return dict(report, reason=str(exc))
    return dict(report, status="roll_release_geometry_checked", opening_jaws_m=commands[:, checker.jaws].tolist())


def screen_upright_release(checker, lower, standing_paths, opened_jaws, retreat_arm, *, progress=None):
    """Check opening and retreat against an already qualified standing and settling envelope."""
    paths = np.asarray(standing_paths, dtype=float)
    retreat = np.asarray(retreat_arm, dtype=float)
    if (paths.ndim != 4 or paths.shape[2:] != (4, 4) or paths.shape[0] < 2 or paths.shape[1] < 2
            or not np.isfinite(paths).all() or not np.allclose(paths[:, :, 3], [0., 0., 0., 1.])
            or np.any(paths[:, :, 2, 2] < np.cos(np.deg2rad(1.)))):
        raise Rejected("upright release needs a standing envelope with at least two poses per hypothesis")
    start = lower[checker.indices]
    if (retreat.ndim != 2 or retreat.shape[1] != len(checker.indices) or not len(retreat)
            or not np.isfinite(retreat).all() or np.max(abs(np.diff(np.vstack((start, retreat)), axis=0))) > .12
            or np.max(abs(retreat[-1] - start)) < 1e-4):
        raise Rejected("release needs a finite, continuous and nonzero open retreat")
    report = dict(status="upright_release_geometry_rejected", retreat_checks=[], arm_commands=0)
    try:
        def checkpoint(opening):
            report["opening"] = opening
            progress(dict(report, status="checking_upright_opening"))

        opening = screen_open_roll(checker, lower, paths, opened_jaws, hypotheses=range(len(paths)),
                                   progress=checkpoint if progress is not None else None)
        report["opening"] = opening
        if opening["status"] != "roll_release_geometry_checked":
            return dict(report, reason=opening["reason"])
        opened = lower.copy()
        opened[checker.jaws] = opened_jaws
        for i, sequence in enumerate(paths):
            for j, pose in enumerate(sequence):
                entry = dict(hypothesis=i, settling_pose=j)
                report["retreat_checks"].append(entry)
                checker.place(pose, opened)
                if contact_depths(checker.world):
                    raise Rejected("open retreat starts in contact within the standing envelope")
                entry["swept_samples"] = verify_sweep(checker.world, start, retreat, {})
            if progress is not None and (i + 1) % 8 == 0:
                progress(dict(report, status="checking_upright_retreat"))
    except Rejected as exc:
        return dict(report, reason=str(exc))
    finally:
        checker.place(paths[0, 0], lower)
    return dict(report, status="upright_release_geometry_checked")


def near_upright_settling_samples(pose, surface):
    """Sample the small leveling motion around the observed lowest base contact."""
    pose = np.asarray(pose, dtype=float)
    up = np.array([0., 0., 1.])
    cross = np.cross(pose[:3, 2], up)
    sine = np.linalg.norm(cross)
    angle = np.arctan2(sine, pose[2, 2])
    if not np.isfinite(angle) or angle > np.deg2rad(1.):
        raise Rejected("standing release pose is outside the one degree settling window")
    if sine < 1e-10:
        return np.repeat(pose[None], 5, axis=0)
    skin = surface @ pose[:3, :3].T + pose[:3, 3]
    pivot = skin[int(skin[:, 2].argmin())]
    level = float(pivot[2])
    samples = [pose.copy()]
    for fraction in (.25, .50, .75, 1.):
        turn = Rotation.from_rotvec(cross * (angle * fraction / sine)).as_matrix()
        current = pose.copy()
        current[:3, :3] = turn @ pose[:3, :3]
        current[:3, 3] = pivot + turn @ (pose[:3, 3] - pivot)
        skin_z = (surface @ current[2, :3] + current[2, 3]).min()
        shift = level - skin_z
        if abs(shift) > .0002:
            raise Rejected("near upright leveling would lose the observed base support")
        current[2, 3] += shift
        samples.append(current)
    return np.asarray(samples)


def split_outward_ik(checker,standing,opened,lateral_m):
    if lateral_m not in (-.004,-.005,-.006):
        raise Rejected("unreviewed split exit")
    cursor=opened.copy()
    paths=[]
    for _ in range(2):
        path=outward_retreat_ik(checker,standing,cursor,distance_m=.0125,
                                lateral_m=lateral_m,linear=True)
        paths.append(path)
        cursor[checker.indices]=path[-1]
    return np.vstack(paths)


def full_outward_ik(checker,standing,opened,lateral_m,checks,*,split=False):
    from shelf_arm_frames import measured_exit
    if lateral_m not in ((-.004,-.005,-.006) if split else (0.,-.004,.004,-.006,.006)):
        raise Rejected("unreviewed lateral increment")
    cursor=opened.copy()
    paths=[]
    for block in range(5):
        if split:
            part=split_outward_ik(checker,standing,cursor,lateral_m)
        else:
            part=outward_retreat_ik(checker,standing,cursor,distance_m=.025,lateral_m=lateral_m)
        paths.append(part)
        cursor[checker.indices]=part[-1]
        evidence=measured_exit(checker,cursor)
        checks.append(evidence)
        if evidence["clear"]:
            return np.vstack(paths)
    raise Rejected("open withdrawal still inside shelf")


def outward_retreat_ik(checker, standing, opened, *, distance_m=.040, lateral_m=0., lift_m=0., yaw_deg=0.,linear=False):
    import mplib
    import os

    if not np.isfinite(distance_m) or not 0. < distance_m <= .04:
        raise Rejected("upright release retreat is limited to 40 mm")
    if (not np.isfinite([lateral_m, lift_m, yaw_deg]).all() or abs(lateral_m) > .006
            or not 0. <= lift_m <= .006 or abs(yaw_deg) > 8.):
        raise Rejected("retreat offsets exceed the local empty-hand search window")
    planner = checker.pp
    fk = planner.pinocchio_model
    indices = checker.indices
    fixed = np.ones(len(opened), dtype=bool)
    fixed[indices] = False
    checker.place(standing, opened)
    fk.compute_forward_kinematics(opened)
    reference = fk.get_link_pose(planner.move_group_link_id).to_transformation_matrix()
    direction = -checker.scene.plan_from_slot[:3, 1]
    diagonal = lateral_m * checker.scene.plan_from_slot[:3, 0] + lift_m * checker.scene.plan_from_slot[:3, 2]
    vertical = checker.scene.plan_from_slot[:3, 2]
    cursor = opened.copy()
    path = []
    for distance in np.linspace(0., distance_m, 1 + int(np.ceil(distance_m / .002)))[1:]:
        desired = reference[:3, 3] + distance * direction
        t = np.clip((distance - .006) / (distance_m - .006), 0., 1.) if distance_m > .006 else 0.
        mix = t * t * (3. - 2. * t)
        if linear or (lateral_m==-.006 and os.environ.get("CONTACT_EARLY_EXIT")=="1"):
            mix=distance/distance_m
        desired += mix * diagonal
        orientation = Rotation.from_rotvec(vertical * np.deg2rad(yaw_deg) * mix).as_matrix() @ reference[:3, :3]
        quat = Rotation.from_matrix(orientation).as_quat()[[3, 0, 1, 2]]
        status, q = planner.IK(mplib.Pose(p=desired, q=quat), cursor.copy(), fixed,
                               n_init_qpos=8, return_closest=True, verbose=False)
        if status != "Success" or np.max(abs(q[indices] - cursor[indices])) > .06:
            if os.environ.get("CONTACT_EXIT_LOCAL")!="1":
                raise Rejected(f"open outward retreat cannot keep a continuous IK branch at {distance * 1e3:.1f} mm")
            from screen_supported_roll_arm96 import bounded_local_ik
            def palm(config):
                fk.compute_forward_kinematics(config)
                return fk.get_link_pose(planner.move_group_link_id).to_transformation_matrix()
            goal=np.eye(4)
            goal[:3,:3]=orientation
            goal[:3,3]=desired
            q,info=bounded_local_ik(palm,goal,cursor,indices,planner.joint_limits)
            if q is None or not np.isfinite(q).all() or np.max(abs(q[indices]-cursor[indices]))>.06:
                raise Rejected(f"local open retreat at {distance*1000:.1f} mm: {info}")
            planner.robot.set_qpos(q,True)
            checker.world.set_qpos_all(q[indices])
            hits=checker.world.check_collision()
            if hits:
                pairs=sorted({tuple(sorted((hit.link_name1,hit.link_name2))) for hit in hits})
                raise Rejected(f"local open retreat collision at {distance*1000:.1f} mm: {pairs}")
        cursor[indices] = q[indices]
        fk.compute_forward_kinematics(cursor)
        measured = fk.get_link_pose(planner.move_group_link_id).to_transformation_matrix()
        if (np.linalg.norm(measured[:3, 3] - desired) > .0005
                or Rotation.from_matrix(measured[:3, :3] @ orientation.T).magnitude() > np.deg2rad(.5)):
            raise Rejected("open outward retreat does not track the checked wrist pose")
        path.append(cursor[indices].copy())
    return np.asarray(path)
