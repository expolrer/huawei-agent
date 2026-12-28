"""Local two-tick loaded-grasp response estimated from matched replays."""

import numpy as np


def fit_joint_response(hold, probes, *, minimum_excitation_rad=.0002):
    """Separate ongoing drift from response to a new endpoint command.

    Probes contain (endpoint increment, measured displacements). They may
    terminate early. The result is a finite screening model, not a bound.
    """
    hold = np.asarray(hold, dtype=float)
    if hold.shape != (2, 7) or not np.isfinite(hold).all() or not probes:
        raise ValueError("two matched finite hold samples are required")
    gains = np.zeros((2, 7))
    excitation = np.zeros((2, 7), dtype=int)
    scatter = np.zeros((2, 7))
    traces = []
    for command, readings in probes:
        c, q = np.asarray(command, dtype=float), np.asarray(readings, dtype=float)
        if (c.shape != (7,) or q.shape not in ((1, 7), (2, 7))
                or not np.isfinite(c).all() or not np.isfinite(q).all()):
            raise ValueError("invalid matched joint response experiment")
        traces.append((c, q - hold[:len(q)]))
    for tick, default in enumerate((.18, .34)):
        for axis in range(7):
            rows = [(c[axis], y[tick, axis]) for c, y in traces if tick < len(y)]
            valid = [(c, y) for c, y in rows if abs(c) >= minimum_excitation_rad]
            excitation[tick, axis] = len(valid)
            gains[tick, axis] = np.clip(sum(c*y for c, y in valid)/sum(c*c for c, _ in valid), 0., 1.2) if valid else default
            scatter[tick, axis] = max((abs(y - c*gains[tick, axis]) for c, y in rows), default=0.)
    return dict(hold=hold, gains=gains, excitation=excitation, scatter=scatter)


def response_curves(model, delta):
    """Screen coupled drift and several per-joint gain perturbations."""
    command = np.asarray(delta, dtype=float)
    hold, g = model["hold"], model["gains"]
    a = np.clip(.05+model["scatter"]/.001, .06, .30)
    # Isolated wrist-roll scenarios cover the poorly excited last axis.
    wrist = np.array([0., 0., 0., 0., 0., 0., 1.])
    alterations = ((1., g), (.85, g), (1.15, g), (1., np.maximum(g-a, 0.)), (1., g+a),
                   (1., g*(1.-wrist)), (1., g+wrist*.35))
    out = []
    phase = np.arange(1, 5)[:, None]/4.
    for drift_scale, gain in alterations:
        u, v = drift_scale*hold + gain*command
        out.append(np.vstack((phase*u, u+phase*(v-u))))
    return np.asarray(out)


def response_direction_seeds(trajectories, observers, *, cap_rad, lift_channels, gain_m=.00004):
    """Propose joint commands with linear margins for all measured responses.

    The linear model is only a seed generator. Exact geometry must recheck
    all candidate curves, including their initial support contacts.
    """
    from scipy.optimize import linprog

    zero = np.zeros(7)
    eps = .0001
    drift = trajectories(zero)
    dq = np.stack([(trajectories(eps * axis)-drift)/eps for axis in np.eye(7)], axis=-1)
    rows = []
    for measure in observers:
        base = np.asarray(measure(zero))
        grad = np.stack([(np.asarray(measure(eps*a))-np.asarray(measure(-eps*a)))/(2*eps) for a in np.eye(7)], axis=-1)
        if (base.shape != (lift_channels+2,) or grad.shape != (lift_channels+2, 7)
                or not np.isfinite(base).all() or not np.isfinite(grad).all()):
            raise ValueError("invalid geometric linearization")
        rows.append((drift@grad.T, np.einsum("cj,mtjk->mtck", grad, dq)))

    seeds = []
    diagnostics = []
    for group in (0, 1):
        for scale in (.70, .85, 1.):
            a, b = [], []
            for drift_rows, gradients in rows:
                for model in range(len(drift_rows)):
                    for tick in range(drift_rows.shape[1]):
                        terminal = tick == drift_rows.shape[1]-1
                        for channel in range(lift_channels+2):
                            required = terminal and (channel < lift_channels or channel == lift_channels+group)
                            target = gain_m if required else 0.
                            a.append(np.r_[-gradients[model,tick,channel], float(required)])
                            b.append(drift_rows[model,tick,channel]-target)
            # Scale the joint variables and clearance slack before the LP.
            limits = np.r_[np.full(7, cap_rad*scale), .001]
            outcome = linprog(np.r_[np.zeros(7), -1.], A_ub=np.asarray(a)*limits*1e4, b_ub=np.asarray(b)*1e4,
                              bounds=[(-1., 1.)]*8, method="highs")
            summary = dict(gap_group=group, fraction=scale, status=int(outcome.status))
            if outcome.success:
                q=outcome.x*limits
                margin=float(q[-1])
                summary["linear_margin_m"]=margin
                seeds.append(q[:7])
            diagnostics.append(summary)
    return seeds, diagnostics
