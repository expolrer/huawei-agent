"""Conservative clearance screen for a first observation move while holding."""

import numpy as np
from scipy.spatial.transform import Rotation

from clearance_audit import pivot_contact_audit


def displacement_margin(radius, height, *, center_box_m=.0008, tilt_box_deg=.3, roll_radius_deg=2.5):
    """Upper bound from translation, off-axis orientation, and axial roll."""
    farthest = np.hypot(radius, height / 2.)
    shift = np.sqrt(3.) * center_box_m
    off_axis = 2. * farthest * np.sin(np.deg2rad(np.sqrt(2.) * tilt_box_deg) / 2.)
    axial = 2. * radius * np.sin(np.deg2rad(roll_radius_deg) / 2.)
    return dict(translation_m=float(shift), tilt_m=float(off_axis), axial_roll_m=float(axial),
                total_m=float(shift + off_axis + axial))


def known_hazard_gaps(scene, slot_pose):
    import mplib
    from mplib.collision_detection.fcl import DistanceRequest, FCLObject, distance

    matrix = scene.plan_from_slot @ slot_pose
    q = Rotation.from_matrix(matrix[:3, :3]).as_quat()[[3, 0, 1, 2]]
    target = FCLObject(scene.label, mplib.Pose(p=matrix[:3, 3], q=q), scene.shapes, scene.offsets)
    request = DistanceRequest()
    # Track closed gates separately from the deck/rail contacts. Neighbor
    # clearance is never subject to the initial-support exception.
    gaps = []
    for name, obs in scene.obstacles:
        if "food." not in name and "cola_gate_" not in name:
            continue
        value = float(distance(target, obs, request).min_distance)
        gaps.append(dict(obstacle=name, distance_m=value if np.isfinite(value) else None))
    return sorted(gaps, key=lambda r: -np.inf if r["distance_m"] is None else r["distance_m"])


def examine_micro_motion(scene, model, fit_pose, texture, resting_gates):
    """Measure, but do not mistake, a nominal payload pass for a motion certificate."""
    best = texture.get("best")
    if best is None:
        return dict(status="texture_pose_not_observed", motion_authorized=False)
    pose = np.asarray(fit_pose).copy()
    pose[:3, :3] = pose[:3, :3] @ Rotation.from_euler("z", best["degrees"], degrees=True).as_matrix()
    height = float(model.z[-1])
    center = pose[:3, 3] + .5 * height * pose[:3, 2]
    # Test a neighborhood even if the photometric peak appears narrow. The
    # finite photometric search itself does not exclude all other axial rolls.
    envelope = displacement_margin(float(model.radius.max()), height)
    gaps = known_hazard_gaps(scene, pose)
    minimum = gaps[0]["distance_m"] if gaps else None
    require_more = minimum is None or minimum <= envelope["total_m"]
    candidates = []
    for move in ((0., 0., .001), (0., 0., .002), (0., 0., .003),
                 (-.001, 0., .001), (-.001, 0., .002),
                 (0., -.001, .002), (0., 0., .0025)):
        for angle in (0., -.6, .6):
            candidates.append(dict(move_slot_m=list(move), axis_slot=[0., 1., 0.], degrees=angle))
    nominal = pivot_contact_audit(scene, pose, center, candidates, resting_gates)
    return dict(status="starting_clearance_not_certified" if require_more else "requires_full_supported_set_and_arm_check",
                fitted_roll_deg=best["degrees"], minimum_hazard_gap_m=minimum, nearest=gaps[:8],
                neighborhood_clearance_required=envelope, nominal_payload_only=nominal,
                motion_authorized=False,
                scope="necessary clearance screen; not a proof for all visually compatible poses")
