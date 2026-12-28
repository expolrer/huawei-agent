"""Find a short loaded-grip motion with gated simulated tracking uncertainty."""

from collections import Counter

import numpy as np


def scan_loaded_joint_departure(candidates, load_offset, observe, *, support_names,
                                hypotheses, models, goal_gain_m=.00008, supported_prefix=False,
                                support_levels=None, goal_lift_m=.00004, response_paths=None):
    """Screen relative joint deltas from the observed loaded equilibrium.

    A response model gives the motion gain and fraction of observed load
    offset that can appear at the endpoint. Both begin at zero displacement.
    The supplied observer evaluates a finite set of bounded pose hypotheses.
    A supported prefix leaves no less clearance in either group and widens
    at least one gap. It must not be described as a completed departure.
    When provided, support_levels reports stable geometric height channels
    such as the payload's lower envelope, center, and local guide patch.
    A measured response model can supply sampled curves instead of scalar
    gains; endpoint and intermediate collision gates are the same.
    """
    load_offset = np.asarray(load_offset, dtype=float)
    hypotheses = tuple(hypotheses)
    models = tuple(models)
    candidates = tuple(np.asarray(delta, dtype=float) for delta in candidates)
    if (load_offset.shape != (7,) or not np.isfinite(load_offset).all()
            or np.max(abs(load_offset)) > .002 or not 1 <= len(hypotheses) <= 8
            or not 1 <= len(candidates) <= 3500 or not 1 <= len(models) <= 12
            or any(not .40 <= g <= 1.25 or not 0. <= b <= 1. for g, b in models)
            or not np.isfinite(goal_gain_m) or not 0. <= goal_gain_m <= .001
            or not np.isfinite(goal_lift_m) or not 0. < goal_lift_m <= .001
            or (support_levels is not None and not callable(support_levels))
            or (response_paths is not None and not callable(response_paths))
            or any(d.shape != (7,) or not np.isfinite(d).all() or np.max(abs(d)) > .020 for d in candidates)):
        raise ValueError("invalid loaded departure search")

    zero = np.zeros(7)
    baselines = [observe(h, zero) for h in hypotheses]
    depth_ref = [x[0] for x in baselines]
    gap_ref = [np.asarray(x[1], dtype=float) for x in baselines]
    level_ref = None if support_levels is None else [np.asarray(support_levels(h, zero)) for h in hypotheses]
    level_shape = None if level_ref is None else level_ref[0].shape
    if (any(x is None or set(x) - support_names
            or any(not np.isfinite(d) or not 0. <= d <= .003 for d in x.values()) for x in depth_ref)
            or any(x.shape != (2,) or not np.isfinite(x).all() or np.min(x) < 0. for x in gap_ref)
            or (level_ref is not None and any(x.ndim != 1 or not 1 <= x.size <= 8 or x.shape != level_shape
                                             or not np.isfinite(x).all() for x in level_ref))):
        return dict(status="loaded_start_not_admitted", tested=0, candidates=[], motion_authorized=False,
                    starting_contacts=depth_ref, starting_gaps_m=[g.tolist() for g in gap_ref])

    reasons = Counter()
    approved = []
    evaluated = 0
    for delta in candidates:
        options = [gain * delta + fraction * load_offset for gain, fraction in models]
        if response_paths is None:
            paths = [np.arange(1, 9)[:, None] / 8. * point for point in options]
        else:
            paths = np.asarray(response_paths(delta), dtype=float)
            if (paths.ndim != 3 or not 1 <= len(paths) <= 32 or not 4 <= paths.shape[1] <= 32
                    or paths.shape[2] != 7 or not np.isfinite(paths).all() or np.max(np.abs(paths)) > .025):
                raise ValueError("invalid measured response curves")
            options = paths[:, -1]
        # Check endpoints before subtler intermediate failures; rejected
        # candidates never become inputs to the physical controller.
        minimum_gain = np.inf
        minimum_lift = np.inf
        endpoints_ok = True
        for i, pose in enumerate(hypotheses):
            for point in options:
                if level_ref is not None:
                    levels = np.asarray(support_levels(pose, point))
                    if (levels.shape != level_shape or not np.isfinite(levels).all()
                            or np.min(levels - level_ref[i]) < goal_lift_m):
                        reasons["endpoint_payload_does_not_lift"] += 1
                        endpoints_ok = False
                        break
                    minimum_lift = min(minimum_lift, float(np.min(levels - level_ref[i])))
                depths, gaps = observe(pose, point)
                if depths is None or set(depths) - depth_ref[i].keys():
                    reasons["endpoint_new_contact"] += 1
                    endpoints_ok = False
                    break
                g = np.asarray(gaps, dtype=float) - gap_ref[i]
                if (g.shape != (2,) or not np.isfinite(g).all()
                        or (np.min(g) < -1e-6 or np.max(g) < goal_gain_m if supported_prefix
                            else np.min(g) < goal_gain_m)):
                    reasons["endpoint_clearance_gain"] += 1
                    endpoints_ok = False
                    break
                if depths and not supported_prefix:
                    reasons["endpoint_support_remains"] += 1
                    endpoints_ok = False
                    break
                minimum_gain = min(minimum_gain, float(np.max(g) if supported_prefix else np.min(g)))
            if not endpoints_ok:
                break
        evaluated += 1
        if not endpoints_ok:
            continue

        fault = None
        for i, pose in enumerate(hypotheses):
            for path in paths:
                active = dict(depth_ref[i])
                for point in path:
                    if level_ref is not None:
                        levels = np.asarray(support_levels(pose, point))
                        if (levels.shape != level_shape or not np.isfinite(levels).all()
                                or np.any(levels < level_ref[i] - 1e-6)):
                            fault = "edge_payload_drops"
                            break
                    depths, gaps = observe(pose, point)
                    if depths is None or set(depths) - active.keys():
                        fault = "edge_new_or_renewed_contact"
                    elif any(d > active[k] + 1e-6 for k, d in depths.items()):
                        fault = "edge_support_intensified"
                    elif not np.isfinite(gaps).all() or np.any(np.asarray(gaps) < gap_ref[i] - 1e-6):
                        fault = "edge_below_starting_clearance"
                    if fault:
                        break
                    active = {k: min(d, active[k]) for k, d in depths.items()}
                if fault:
                    break
            if fault:
                break
        if fault:
            reasons[fault] += 1
            continue
        item = dict(delta_rad=delta.tolist(), minimum_gain_m=minimum_gain)
        if level_ref is not None:
            item["minimum_payload_lift_m"] = minimum_lift
        approved.append(item)

    approved.sort(key=lambda x: (-x.get("minimum_payload_lift_m", 0.), -x["minimum_gain_m"]))
    return dict(status="loaded_joint_candidates_found" if approved else "no_loaded_joint_candidate",
                tested=evaluated, admitted_count=len(approved), rejection_counts=dict(reasons),
                starting_contacts=depth_ref, starting_gaps_m=[g.tolist() for g in gap_ref],
                models=[list(model) for model in models], candidates=approved[:12],
                lift_gate_m=goal_lift_m if level_ref is not None else None,
                phase="supported_prefix" if supported_prefix else "full_departure", motion_authorized=False)
