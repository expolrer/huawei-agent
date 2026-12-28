"""Simulation only: preview plus a terminal prior common to all 267 fit episodes."""
import numpy as np
import osqp
from scipy import sparse

STEP = .9 / 20
ACC = 2.5 / 400


REST = np.array([0.270273361991502, 1.0098495802398857, -2.0999497002129437,
                 2.1064503186672825, -0.7463546357988251, -0.09690203914335255,
                 -0.4578571529934601])


def controller(start):
    assert start.shape == (8, 7) and np.isfinite(start).all()
    nenv, horizon = 8, 16
    size = nenv*7
    # Decision variables are joint displacement from the last issued position.
    eye = sparse.eye(horizon)
    diff = eye - sparse.diags(np.ones(horizon-1), -1)
    single = sparse.vstack([diff, diff@diff])
    mat = sparse.kron(sparse.eye(size), single, format='csc')
    weight = np.tile(np.r_[np.ones(6), np.full(10, .25)], size)
    bounds = np.tile(np.repeat([STEP, ACC], horizon), size)
    problem = osqp.OSQP()
    problem.setup(P=sparse.diags(weight, format='csc'), q=np.zeros_like(weight),
                  A=mat, l=-bounds, u=bounds, eps_abs=1e-8, eps_rel=1e-8,
                  verbose=False, max_iter=20000, check_termination=10)
    last = start.copy()
    vel = np.zeros_like(start)
    recent = []

    elapsed = 0
    aligned = np.zeros(nenv, dtype=bool)

    def issue(raw, measured):
        nonlocal last, vel, elapsed
        assert measured.shape == last.shape and np.isfinite(measured).all()
        assert raw.shape == (nenv, horizon, 8) and np.isfinite(raw).all()
        recent.append(raw.astype(np.float64))
        if len(recent) > 3:
            recent.pop(0)
        chunk = blend(np.stack(recent))[-1]
        # Do not steer a lagging rollout straight to the endpoint from the shelf.
        if elapsed >= 198:
            aligned[:] |= (np.abs(measured - REST).max(1) < np.deg2rad(2.0)) & (
                np.abs(last - REST).max(1) < np.deg2rad(2.0))
            chunk[aligned, :, :7] = REST
        elapsed += 6
        out = []
        target = (chunk[:,:,:7] - last[:,None,:]).transpose(0,2,1).reshape(-1)
        # The first acceleration is x[0] - v_prev; all others use the second difference.
        bias = np.zeros_like(bounds)
        bias[horizon::2*horizon] = vel.ravel()
        problem.update(q=-weight*target, l=bias-bounds, u=bias+bounds)
        sol = problem.solve(raise_error=True)
        if sol.info.status != 'solved' or not np.isfinite(sol.x).all():
            raise ValueError(sol.info.status)
        path = last[None]+sol.x.reshape(nenv,7,horizon).transpose(2,0,1)
        for point in path[:6]:
            # Limit solver tolerance before issuing a point; reject larger corrections.
            vel = np.clip(np.clip(point-last, vel-ACC, vel+ACC), -STEP, STEP)
            last = last + vel
            if abs(point-last).max() > 1e-5:
                raise ValueError('preview tolerance')
            out.append(last)
        return np.concatenate((np.stack(out), chunk[:, :6, 7:8].transpose(1,0,2).clip(0,.1)), axis=2), aligned.copy()

    return issue


def blend(chunks):
    """Combine only overlapping predictions for the same instant; prefer current feedback."""
    assert chunks.ndim == 4 and chunks.shape[2:] == (16,8)
    total = chunks.copy()
    weights = np.ones((len(chunks),1,16,1))
    for age, weight in ((1,.5),(2,.25)):
        offset = age*6
        total[age:,:,:-offset] += weight*chunks[:-age,:,offset:]
        weights[age:,:,:-offset] += weight
    return total/weights
