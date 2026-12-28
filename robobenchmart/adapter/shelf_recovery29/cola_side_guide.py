"""Screen an offset single-pad guide with the bottle supported by the original shelf."""

import numpy as np

from carry_check import FINGERS
from cola_contact_torque import radial_contact_load
from cola_planar_reposition import angle_to_aisle_sign, planar_pose
from cola_supported_pivot import check_payload_path
from recovery import Rejected
from screen_supported_roll_arm96 import bounded_local_ik, pad_and_arm_contacts
from shelf_arm_frames import require_arm_frames


def yaw_lever(point, direction, pose, height, pivot_fraction):
    arm = np.asarray(point) - (pose[:3, 3] + height * pivot_fraction * pose[:3, 2])
    return angle_to_aisle_sign(pose) * float(np.cross(arm, direction)[2])


def guide_shifts(axis, mode):
    sign = {"side-neck": 1., "side-heel": -1.}[mode]
    axis = np.r_[axis[:2], 0.]
    axis /= np.linalg.norm(axis)
    return [(float(m), m * sign * axis) for m in (.018, .030, .042, .054)]


def subdivisions(a, b, interval):
    return np.linspace(a, b, 1 + max(1, int(np.ceil(np.max(abs(a - b)) / interval))))[1:]


def off_pad_depths(witnesses):
    depths = {}
    for w in witnesses:
        if not w["in_pad_axial_band"]:
            key = (w["finger"], "distal" if w["palm_xyz_m"][2] > .026 else "proximal")
            depths[key] = max(depths.get(key, 0.), w["depth_m"])
    return depths


def check_unload_step(previous, current):
    if not current.keys() <= previous.keys():
        raise Rejected("jaw unload introduces a new off-pad contact")
    if any(d > previous[key] + 1e-7 for key, d in current.items()):
        raise Rejected("jaw unload deepens an original off-pad contact")


def time_guide_segment(a, b, arm, jaw, dt):
    """Stop at each checked node so an IK branch or jaw phase is never blended away."""
    arm_delta = float(np.max(abs(b[arm] - a[arm])))
    jaw_delta = float(np.max(abs(b[jaw] - a[jaw])))
    duration = max(1.875 * arm_delta / .09, np.sqrt(5.78 * arm_delta / .25), 1.875 * jaw_delta / .002)
    steps = max(4, int(np.ceil(duration / dt)))
    u = np.arange(1, steps + 1, dtype=float) / steps
    return a + (u**3 * (10. - 15. * u + 6. * u**2))[:, None] * (b - a)


def screen_side_guide(checker, pose, bottle, limits, dt, *, mode, timed=False):
    from mplib.collision_detection.fcl import CollisionRequest

    seed = checker.start.copy()
    arm, jaw = checker.indices, checker.jaws
    model = checker.pp.pinocchio_model
    jlimits = np.asarray(checker.pp.joint_limits)
    frame = checker.scene.plan_from_slot
    inverse = np.linalg.inv(frame)
    family = np.repeat(pose[None], 3, axis=0)
    family[:, 0, 3] += [0., -.001, .001]
    surface = bottle.support_points(144)
    h = float(bottle.z[-1])
    driver = "l_gripper_finger_link" if mode == "side-neck" else "r_gripper_finger_link"
    pivots = (.10, .50) if mode == "side-neck" else (.50, .85)
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    report = dict(status="side_guide_not_admitted", driver=driver, mode=mode, arm_commands=0, cases=[])

    def palm(q):
        model.compute_forward_kinematics(q)
        return model.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    start_tip = palm(seed)

    def inspect(q, hypothesis, *, stationary_unload=False):
        tip = palm(q)
        witnesses = []
        pads, depth = pad_and_arm_contacts(checker, hypothesis, q, tip, request, evidence=witnesses)
        if depth > .00065:
            raise Rejected("side guide exceeds the 0.65 mm contact depth bound")
        if not stationary_unload and off_pad_depths(witnesses):
            raise Rejected("side guide touches outside the inner pads")
        return pads, witnesses, inverse @ tip

    pads, contact, at = inspect(seed, pose, stationary_unload=True)
    if pads != set(FINGERS):
        raise Rejected("side guide must start from the reviewed bilateral inner-pad grasp")
    point = max((c for c in contact if c["finger"] == driver and c["in_pad_axial_band"]),
                key=lambda w: w["depth_m"])["palm_xyz_m"]
    point = at[:3, :3] @ point + at[:3, 3]
    y = at[:3, 1].copy()
    y[2] = 0.
    if np.linalg.norm(y) < .1:
        raise Rejected("the measured finger closing direction has no horizontal drive")
    drive = y / np.linalg.norm(y)
    if drive @ radial_contact_load(point, pose, bottle) < 0.:
        drive *= -1.
    report["push_direction_shelf"] = drive.tolist()

    def unload(released, row):
        def depth_for(q, variant):
            return off_pad_depths(inspect(q, variant, stationary_unload=True)[1])

        current = [depth_for(seed, v) for v in family]
        row["original_off_pad_contacts"] = [
            [dict(link=link, region=region, depth_m=d) for (link, region), d in sorted(s.items())]
            for s in current
        ]
        for q in released:
            row["last_phase"] = "unload"
            nxt = [depth_for(q, v) for v in family]
            for old, new in zip(current, nxt):
                check_unload_step(old, new)
            row["checks"] += len(family)
            current = nxt
        if any(current):
            raise Rejected("original off-pad contacts do not fully unload with the stationary arm")

    def check_vector(path, row, phase, allowed):
        for q in path:
            row["last_phase"] = phase
            for variant in family:
                pads, _, _ = inspect(q, variant)
                if not pads <= allowed:
                    raise Rejected(f"{phase} touches a forbidden target pad")
                row["checks"] += 1

    def move(q, offset, row, phase, allowed):
        at = palm(q)
        distance = np.linalg.norm(offset)
        if distance < 1e-8:
            return [q]
        result = []
        for t in np.linspace(0., 1., 1 + int(np.ceil(distance / .0025)))[1:]:
            goal = at.copy()
            goal[:3, 3] += frame[:3, :3] @ (offset * t)
            row["last_phase"] = phase
            nxt, detail = bounded_local_ik(palm, goal, q, arm, jlimits)
            row["last_ik"] = detail
            if nxt is None or detail["position_error_m"] > .00018 or detail["angle_error_deg"] > .15:
                raise Rejected(f"{phase} cannot preserve the wrist branch")
            check_vector([(q + nxt) * .5, nxt], row, phase, allowed)
            result.append(nxt)
            q = nxt
        return result

    def verify_timed(nodes, open_count, push_start, row):
        commands = [nodes[0]]
        phases = []
        for i, (a, b) in enumerate(zip(nodes[:-1], nodes[1:])):
            path = time_guide_segment(a, b, arm, jaw, dt)
            commands.extend(path)
            phases.extend(["unload" if i < open_count else "relocate" if i < push_start else "guide"] * len(path))
        commands = np.asarray(commands)
        padded = np.vstack((commands[0], commands, commands[-1]))
        rate = float(np.max(abs(np.diff(padded[:, arm], axis=0))) / dt)
        accel = float(np.max(abs(np.diff(padded[:, arm], n=2, axis=0))) / dt**2)
        jaw_rate = float(np.max(abs(np.diff(padded[:, jaw], axis=0))) / dt)
        row["timed"] = dict(command_count=len(phases), arm_rate_rad_s=rate, arm_accel_rad_s2=accel,
                            jaw_rate_m_s=jaw_rate)
        if rate > .09 or accel > .25 or jaw_rate > .002:
            raise Rejected("retimed guide exceeds the original arm limits or bounded jaw opening rate")
        n_unload = phases.count("unload")
        n_relocate = phases.count("relocate")
        split = n_unload + n_relocate
        pairs = np.stack(((commands[:-1] + commands[1:]) * .5, commands[1:]), axis=1)
        unload(pairs[:n_unload].reshape(-1, len(seed)), row)
        check_vector(pairs[n_unload:split].reshape(-1, len(seed)), row, "timed_reposition", set())
        check_vector(pairs[split:].reshape(-1, len(seed)), row, "timed_guide", {driver})
        require_arm_frames(checker, commands[0, arm], commands[1:, arm], row["timed"])
        row["timed"].update(unload_commands=n_unload, relocate_commands=n_relocate,
                            guide_commands=len(phases) - split, status="command_and_midpoint_geometry_checked")
        report["status"] = row["status"] = "side_guide_timed_geometry_checked"

    for offset_m, along in guide_shifts(pose[:3, 2], mode):
        for opening in (.002, .004):
            row = dict(axial_offset_m=offset_m, jaw_opening_each_m=opening, checks=0)
            report["cases"].append(row)
            try:
                if not check_payload_path(checker, pose, pose[None], surface, limits,
                                          row.setdefault("support", {}), deck_faces_only=True):
                    raise Rejected("unchanged bottle cannot be verified on its own shelf layer")
                open_q = seed.copy()
                open_q[jaw] += opening
                if np.any(open_q[jaw] > jlimits[jaw, 1]):
                    raise Rejected("open step exceeds the calibrated gripper travel")
                released = subdivisions(seed, open_q, .00010)
                unload(released, row)
                check_vector([open_q], row, "open_endpoint", set())
                path = [seed, *released, *move(open_q, along, row, "axial_reposition", set())]
                push_start = len(path) - 1
                q = path[-1]
                origin = palm(q)
                # Advance in 0.10 mm increments so the first useful contact does not skip the depth cap.
                for push in np.arange(.00010, opening + .00201, .00010):
                    row.update(last_phase="advance_pad", advance_m=float(push))
                    goal = origin.copy()
                    goal[:3, 3] += frame[:3, :3] @ (push * drive)
                    nxt, detail = bounded_local_ik(palm, goal, q, arm, jlimits)
                    row["last_ik"] = detail
                    if nxt is None or detail["position_error_m"] > .00008 or detail["angle_error_deg"] > .08:
                        raise Rejected("the local push step cannot track its pose")
                    check_vector([(q + nxt) * .5, nxt], row, "advance_pad", {driver})
                    q = nxt
                    path.append(q)
                    measured = []
                    for variant in family:
                        _, points, at = inspect(q, variant)
                        if not points:
                            break
                        for w in points:
                            point = at[:3, :3] @ w["palm_xyz_m"] + at[:3, 3]
                            inward = radial_contact_load(point, variant, bottle)
                            contribution = float(inward @ drive)
                            lever = min(yaw_lever(point, inward, variant, h, p) for p in pivots)
                            measured.append((lever, contribution, w["depth_m"]))
                    else:
                        lever, facing, _ = np.min(measured, axis=0)
                        row["contact_witness"] = dict(min_lever_m=lever, min_inward_dot=facing,
                                                      max_depth_m=max(w[2] for w in measured))
                        if lever >= .010 and facing >= .55:
                            family_response = [planar_pose(pose, h, angle_to_aisle_sign(pose) * d, pivots[0])
                                               for d in (.05, .10, .15)]
                            if not check_payload_path(checker, pose, np.asarray(family_response), surface, limits,
                                                      row.setdefault("response", {}), deck_faces_only=True):
                                raise Rejected("initial supported yaw response leaves the verified slot envelope")
                            for response in family_response:
                                for x in (-.001, 0., .001):
                                    variant = response.copy()
                                    variant[0, 3] += x
                                    response_pads, _, _ = inspect(q, variant)
                                    if not response_pads <= {driver}:
                                        raise Rejected("initial yaw can sweep onto the opposing finger")
                            joints = np.asarray(path)
                            require_arm_frames(checker, joints[0, arm], joints[1:, arm], row)
                            row["configuration_nodes_rad_m"] = joints.tolist()
                            if timed:
                                verify_timed(joints, len(released), push_start, row)
                                return report
                            report["status"] = row["status"] = "side_guide_contact_geometry_checked"
                            break
                else:
                    raise Rejected("no robust positive-yaw inner-pad witness within the short advance")
            except Rejected as exc:
                row.update(status="side_guide_geometry_rejected", reason=str(exc))
            finally:
                checker.place(pose, seed)
    return report
