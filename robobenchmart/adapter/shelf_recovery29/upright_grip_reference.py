"""Transport a measured upright grasp into visual fallen-pose hypotheses."""

from contextlib import redirect_stdout
from io import StringIO

import numpy as np
from scipy.spatial.transform import Rotation

from local_righting import match_deck_contact
from recovery import Rejected


REFERENCE_TRACE_SHA = "58d775a6ab836e08cdd2e892b8b9cdc256e6118fac06415a1179bfe5d23cd7cd"


def rigid_pose(xyz, wxyz):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(np.roll(wxyz, -1)).as_matrix()
    pose[:3, 3] = xyz
    return pose


def archived_relation(checker, receipt):
    trial = receipt["verified"]
    frames = receipt["first_six_held"]
    if (trial["case"] != "CherrySodaCan" or trial["method"] != "vision" or not trial["held_clear"]
            or trial["trace_sha256"] != REFERENCE_TRACE_SHA or len(frames) != 6
            or any(b["step"] != a["step"] + 1 for a, b in zip(frames, frames[1:]))
            or trial["last_six_minimum_clearance_mm"] < 17 or receipt["front_tilt_deg"] > 1.):
        raise Rejected("invalid archived upright grasp")
    xyz = np.asarray([f["target_xyz"] for f in frames])
    if np.linalg.norm(xyz - xyz[0], axis=1).max() > .002:
        raise Rejected("reference moved during the grasp sample")
    live = checker.start.copy()
    live[checker.indices] = frames[0]["measured_arm"]
    live[checker.jaws] = frames[0]["measured_gripper"]
    pp = checker.pp
    pp.pinocchio_model.compute_forward_kinematics(live)
    palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
    plan = checker.planner.world_from_plan.to_transformation_matrix()
    # Translate the archived TCP pose into the current parked-base frame.
    # This only validates the FK convention; neither base nor arm is moved.
    archived_base = rigid_pose(frames[0]["base_xyz"], frames[0]["base_quat"])
    actual = checker.b.agent.base_link.pose.sp.to_transformation_matrix()
    new_from_old = np.asarray(actual) @ np.linalg.inv(archived_base)
    observed = new_from_old @ rigid_pose(frames[0]["measured_tcp_xyz"], frames[0]["measured_tcp_quat"])
    tip = plan @ palm
    pos_error = float(np.linalg.norm(observed[:3, 3] - tip[:3, 3]))
    rot_error = float(np.rad2deg(Rotation.from_matrix(observed[:3, :3].T @ tip[:3, :3]).magnitude()))
    if pos_error > .0025 or rot_error > 1.:
        raise Rejected(f"archived TCP and current FK disagree: {pos_error:.5f} m / {rot_error:.3f} deg")
    start_slot = np.eye(4)
    start_slot[:3, 3] = np.linalg.solve(checker.frame, new_from_old @ np.r_[xyz[0], 1.])[:3]
    canonical = np.linalg.solve(checker.scene.plan_from_slot @ start_slot, palm)
    return canonical, start_slot, dict(tcp_fk_error_m=pos_error, tcp_fk_error_deg=rot_error,
                                       archived_first_held_step=frames[0]["step"], archived_trace_sha256=REFERENCE_TRACE_SHA)


def screen_reversed_reference(checker, starts, model, receipt):
    import mplib

    relative, dock, evidence = archived_relation(checker, receipt)
    width = float(model.radius.max())
    frame = checker.scene.plan_from_slot
    pp = checker.pp
    seed = checker.start.copy()
    seed[checker.jaws] = np.minimum(seed[checker.jaws], width + .010)
    mask = np.ones(len(seed), dtype=bool)
    mask[checker.indices] = False

    def ik(palm_in_plan, q):
        rot = Rotation.from_matrix(palm_in_plan[:3, :3]).as_quat()[[3, 0, 1, 2]]
        request = mplib.Pose(p=palm_in_plan[:3, 3], q=rot)
        log = StringIO()
        with redirect_stdout(log):
            status, goal = pp.IK(request, q.copy(), mask, n_init_qpos=28, return_closest=True, verbose=True)
        collisions = sorted({s for s in log.getvalue().splitlines() if s.startswith("Collision between")})
        return str(status), goal, collisions

    results = []
    for side, start in enumerate(starts):
        for roll in (0., -45., 45., -90., 90., -135., 135., 180.):
            variant = np.eye(4)
            variant[:3, :3] = Rotation.from_euler("z", roll, degrees=True).as_matrix()
            grasp = variant @ relative
            checker.place(start, seed)
            status, q, collisions = ik(frame @ start @ grasp, seed)
            row = dict(proposal_hypothesis=side, roll_about_can_deg=roll, open_ik=status, collisions=collisions)
            results.append(row)
            if status != "Success":
                continue
            pads = []
            for i, other in enumerate(starts):
                try:
                    pads.append(checker.pad_contact(other, q, width))
                except Rejected as err:
                    row.update(closure_status="rejected", closure_hypothesis=i, reason=str(err))
                    break
            if len(pads) != len(starts):
                continue
            row.update(closure_status="bilateral_on_both_hypotheses", dock_hover=[])
            pp.pinocchio_model.compute_forward_kinematics(q)
            palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
            for i, (other, pad) in enumerate(zip(starts, pads)):
                closed = q.copy()
                closed[checker.jaws] = pad["jaws_m"]
                checker.place(other, closed, attach=True)
                attachment = np.linalg.solve(frame @ other, palm)
                # Test the measured upright jaw approach rather than forcing
                # the same object yaw for opposite end labels.
                for yaw in (-roll, -roll + 180.):
                    upright = dock.copy()
                    upright[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
                    contact = match_deck_contact(checker.scene, upright)
                    if contact is None:
                        row["dock_hover"].append(dict(hypothesis=i, yaw_deg=yaw, status="deck_pose_rejected"))
                        continue
                    hover = contact[0]
                    hover[2, 3] += .003
                    if checker.scene.contacts(hover):
                        row["dock_hover"].append(dict(hypothesis=i, yaw_deg=yaw, status="hover_payload_collision"))
                        continue
                    status, _, collisions = ik(frame @ hover @ attachment, closed)
                    row["dock_hover"].append(dict(hypothesis=i, yaw_deg=yaw, status=status, collisions=collisions))
    return dict(reference=evidence, upright_palm_relative_to_can_m=relative[:3, 3].tolist(),
                reference_upright_origin_slot_m=dock[:3, 3].tolist(), tests=results,
                scope="static screen only, not a motion, a release, or a post-recovery pick")
