"""Score independent standing and the original pick without influencing either."""

import numpy as np
from scipy.spatial.transform import Rotation


def supported_departure_evidence(*, initial_contact_ns, still_touching, clean_substeps,
                                 required_substeps, deck_substeps=None, settle=None):
    """Assess an open-hand unload; zero force alone is not a release."""
    if not np.isfinite(initial_contact_ns) or initial_contact_ns <= 0.:
        return "palm_support_not_established"
    if still_touching:
        return "still_supported_by_hand"
    if clean_substeps < required_substeps:
        return "separation_not_sustained"
    if deck_substeps is None:
        return "separated_standing_not_checked"
    if deck_substeps < required_substeps:
        return "deck_support_not_sustained"
    if settle is None or len(settle) != 3 or not np.isfinite(settle).all():
        return "standing_evidence_missing"
    translation_m, rotation_deg, tilt_deg = settle
    if translation_m > .0012 or rotation_deg > .8 or tilt_deg > 8.:
        return "object_not_standing_stably"
    return "independent_deck_standing_verified"


def standing_after_release(ticks, depth_band_m, *, window=20):
    """Evaluate a fixed window starting after the hand has withdrawn."""
    return _standing(ticks, window, depth_band_m=depth_band_m)


def _standing(ticks, window, *, depth_band_m=None, tilt_limit=8.):
    if len(ticks) < window:
        return dict(status="standing_not_evaluated", observed_steps=len(ticks), required_steps=window)
    samples = ticks[:window]
    steps = [row["tick"] for row in samples]
    if any(b != a + 1 for a, b in zip(steps, steps[1:])):
        return dict(status="standing_not_evaluated", reason="missing consecutive physics steps")
    poses = np.asarray([row["actor_pose_slot"] for row in samples], dtype=float)
    if poses.shape != (window, 4, 4) or not np.isfinite(poses).all():
        return dict(status="standing_not_evaluated", reason="invalid independent pose evidence")
    angles = np.rad2deg(np.arccos(np.clip(poses[:, 2, 2], -1., 1.)))
    xyz = poses[:, :3, 3]
    displacement = float(np.max(np.linalg.norm(xyz - xyz[-1], axis=1)))
    rotation = Rotation.from_matrix(poses[:, :3, :3])
    rotation_drift = float(np.rad2deg(np.max((rotation[-1].inv() * rotation).magnitude())))
    failures = []
    if any(row["held"] or row["arm_supporting"] or not row["hand_withdrawn"] for row in samples):
        failures.append("hand support or grasp still detected inside the standing window")
    if any(row["target_neighbor_contact"] or row["neighbor_disturbed"] for row in samples):
        failures.append("contact with, or disturbance of, another product")
    if max(angles) > tilt_limit+1e-9 or displacement > .0012 or rotation_drift > .8:
        failures.append("object did not remain upright and stationary")
    if depth_band_m is not None and not (
            np.all(abs(xyz[:, 0]) <= .013) and np.all(xyz[:, 1] >= depth_band_m[0])
            and np.all(xyz[:, 1] <= depth_band_m[1])):
        failures.append("object is outside the original front detection envelope")
    if any(not row["on_deck_support"] for row in samples):
        failures.append("physical deck support is not confirmed")
    return dict(status="standing_verified" if not failures else "standing_failed", failures=failures,
                window_ticks=[steps[0], steps[-1]], max_tilt_deg=float(max(angles)), drift_m=displacement,
                rotation_drift_deg=rotation_drift)


def local_righting_score(ticks, *, placement_xy_bounds_m=None, window=20, tilt_limit=8.):
    """Score standing and collision separately from optional landing diagnostics."""
    bounds = None
    if placement_xy_bounds_m is not None:
        bounds = np.asarray(placement_xy_bounds_m, dtype=float)
        if (bounds.shape != (2, 2) or not np.isfinite(bounds).all()
                or not np.all(bounds[:, 0] < bounds[:, 1])):
            raise ValueError("landing diagnostic needs finite x/y placement intervals")
    phases = ("approach", "right", "release", "withdraw", "standing")
    if not ticks or any(t["phase"] not in phases for t in ticks):
        return dict(status="local_righting_not_evaluated", reason="missing execution phase")
    sequence = [phases.index(t["phase"]) for t in ticks]
    if (set(sequence) != set(range(len(phases))) or sequence != sorted(sequence)
            or any(b["tick"] != a["tick"] + 1 for a, b in zip(ticks, ticks[1:]))):
        return dict(status="local_righting_not_evaluated", reason="incomplete or discontinuous execution")
    if any(not isinstance(t.get("non_target_arm_contacts"), list)
           or not isinstance(t.get("new_product_contacts"), list) for t in ticks):
        return dict(status="local_righting_not_evaluated", reason="missing substep contact evidence")
    collisions = [dict(tick=t["tick"], phase=t["phase"], arm=t["non_target_arm_contacts"],
                       payload=t["new_product_contacts"]) for t in ticks
                  if t["non_target_arm_contacts"] or t["new_product_contacts"]]
    standing_ticks = [t for t in ticks if t["phase"] == "standing"]
    standing = _standing(standing_ticks, window, tilt_limit=tilt_limit)
    landing = None
    if bounds is not None and standing["status"] != "standing_not_evaluated":
        xy = np.asarray([t["actor_pose_slot"] for t in standing_ticks[:window]], dtype=float)[:, :2, 3]
        in_zone = bool(np.all((xy >= bounds[:, 0]-1e-12) & (xy <= bounds[:, 1]+1e-12)))
        landing = dict(in_original_placement_zone=in_zone, placement_xy_bounds_m=bounds.tolist(),
                       final_xy_slot_m=xy[-1].tolist())
    before, after = [np.asarray(t["actor_pose_slot"], dtype=float) for t in (ticks[0], ticks[-1])]
    if any(p.shape != (4, 4) or not np.isfinite(p).all() for p in (before, after)):
        return dict(status="local_righting_not_evaluated", reason="missing endpoint pose")
    start_deg, end_deg = [float(np.rad2deg(np.arccos(np.clip(p[2, 2], -1., 1.)))) for p in (before, after)]
    good = not collisions and standing["status"] == "standing_verified" and start_deg > tilt_limit and end_deg <= tilt_limit+1e-9
    return dict(status="local_righting_verified" if good else "local_righting_not_verified",
                tilt_before_deg=start_deg, tilt_after_deg=end_deg, contacts=collisions, standing=standing,
                landing_diagnostics=landing)


def placement_bounds(home_xy):
    center = np.asarray(home_xy, dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("missing original front position")
    return (center[:, None] + np.array([[-.020, .020], [-.010, .010]])).tolist()


def full_shelf_release_score(ticks, *, placement_xy_bounds_m, physics_hz=None, lane_x=None):
    """Require the calibrated original slot in addition to independent standing."""
    if placement_xy_bounds_m is None:
        raise ValueError("full shelf recovery requires the calibrated original slot zone")
    # Archived trials without clock and contour evidence use the original protocol.
    current = physics_hz is not None or lane_x is not None
    options = {}
    if current:
        if (physics_hz is None or not np.isfinite(physics_hz) or physics_hz <= 0
                or np.shape(lane_x) != (2,) or not np.isfinite(lane_x).all() or lane_x[0]>=lane_x[1]):
            raise ValueError("invalid physics clock or lane")
        standing = [t for t in ticks if t["phase"]=="standing"]
        required = int(np.ceil(physics_hz))+1
        if len(standing)<required:
            return dict(status="full_shelf_release_not_evaluated",required_samples=required,
                        observed_samples=len(standing))
        options = dict(window=len(standing), tilt_limit=5.)
        for t in ticks:
            if t["phase"] not in ("release","withdraw","standing"):
                continue
            span = t.get("target_span_x_m")
            if (np.shape(span)!=(2,) or not np.isfinite(span).all()
                    or not lane_x[0]<=span[0]<span[1]<=lane_x[1]
                    or t["neighbor_disturbed"] or t["target_neighbor_contact"]):
                return dict(status="full_shelf_release_not_verified",tick=t["tick"],
                            reason="lane clearance or neighbor safety not established")
    result = local_righting_score(ticks, placement_xy_bounds_m=placement_xy_bounds_m, **options)
    if current:
        result.update(standing_seconds=(len(standing)-1)/physics_hz, tilt_limit_deg=5.)
    if result["status"] == "local_righting_not_evaluated":
        return dict(result, status="full_shelf_release_not_evaluated")
    landing = result["landing_diagnostics"]
    if result["status"] != "local_righting_verified":
        return dict(result, status="full_shelf_release_not_verified")
    if not landing or not landing["in_original_placement_zone"]:
        return dict(result, status="full_shelf_release_wrong_slot")
    return dict(result, status="full_shelf_release_verified")


def original_pick_score(trace, result):
    """Mirror the existing front-stop trial's final six ticks and 17 mm gate."""
    if result is None:
        return dict(status="original_pick_not_run", held_clear=False)
    events = [row.get("event") or {} for row in trace]
    last = events[-6:]
    terminal = len(last) == 6 and all(e.get("held") and e.get("target_neighbor_contact") is False
                                      and e.get("clearance_m", -np.inf) >= .017 for e in last)
    return dict(status="original_pick_scored", physical_grasp=bool(result.get("reached_grasp")),
                held_clear=bool(result.get("held_clear") and terminal), steps=len(events),
                terminal_steps=last, original_result=result)
