"""Fit and test a sensor-relative close-readiness signal, without controlling the robot."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.special import expit

from depth_grasp_target_anchor import anchor_from_mask, load, read_verified_example
from verify_depth_grasp_lane_evidence import rotation_deg


EARLY_MARGIN_TICKS = 6
MAX_READY_SPEED_M_S = .025
MIN_SCALE = np.r_[np.full(3, .015), np.full(3, .01), np.full(3, .1), .01]
CONTEXT_SCALE = np.array([.03,.03,.15])


def features(centre, span, r, p, tcp, quat_wxyz, speed):
    tool = Rotation.from_quat(np.asarray(quat_wxyz)[[1, 2, 3, 0]]).inv()
    return np.r_[tool.apply(p + r @ centre - tcp), span, tool.apply(r[:, 2]), speed]


def causal_motion_context(tcp):
    """Use only TCP measurements already seen in the current pick, never camera history."""
    tcp = np.asarray(tcp,dtype=float)
    if tcp.ndim != 2 or tcp.shape[1:] != (3,) or not len(tcp) or not np.isfinite(tcp).all():
        raise ValueError("Expected finite measured TCP positions")
    travel = np.linalg.norm(np.diff(tcp,axis=0),axis=1)
    path = np.r_[0.,np.cumsum(travel)]
    stationary = np.zeros(len(tcp))
    for t,step in enumerate(travel,1):
        if 20.*step <= MAX_READY_SPEED_M_S:
            stationary[t] = min(stationary[t-1]+1.,20.)
    return np.c_[np.minimum(path,.75), np.linalg.norm(tcp-tcp[0],axis=1), stationary/20.]


def fit_readiness(x, y):
    centre = x.mean(axis=0)
    floor = MIN_SCALE if x.shape[1] == len(MIN_SCALE) else np.r_[MIN_SCALE,CONTEXT_SCALE]
    scale = np.maximum(x.std(axis=0), floor)
    z = np.c_[(x - centre) / scale, np.ones(len(x))]
    spread = np.bincount(y, minlength=2)
    if min(spread) < 1:
        raise ValueError("Readiness fit needs both recorded approach and close-entry examples")
    weights = .5 / spread[y]

    def objective(theta):
        logits = z @ theta
        penalty = .01 * np.sum(theta[:-1]**2)
        loss = np.dot(weights, np.logaddexp(0., logits) - y * logits) + penalty
        grad = z.T @ (weights * (expit(logits) - y)) + .02 * np.r_[theta[:-1], 0.]
        return loss, grad

    result = minimize(objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Readiness fit did not converge")
    return centre, scale, result.x


def first_ready(scores, speed, threshold, dwell):
    if not 1 <= dwell or not 0. < threshold < 1. or scores.shape != speed.shape:
        raise ValueError("Invalid readiness gate")
    ready = np.isfinite(scores) & (scores >= threshold) & (speed <= MAX_READY_SPEED_M_S)
    return next((t for t in range(dwell-1,len(ready)) if ready[t-dwell+1:t+1].all()), None)


def observed_pose_delta(candidate, recorded):
    return dict(tcp_displacement_m=float(np.linalg.norm(np.asarray(candidate["measured_tcp_xyz"])-recorded["measured_tcp_xyz"])),
                tcp_turn_deg=rotation_deg(candidate["measured_tcp_quat"],recorded["measured_tcp_quat"]),
                target_displacement_m=float(np.linalg.norm(np.asarray(candidate["target_xyz"])-recorded["target_xyz"])),
                max_arm_delta_rad=float(np.max(np.abs(np.asarray(candidate["measured_arm"])-recorded["measured_arm"]))))


def episode(record, collection, with_context=False):
    proof = read_verified_example(record, collection)
    e = proof["phase_first_close_index"]
    folder = collection / f"level_{proof['level']}_column_{proof['column']:02d}"
    pick = load(folder / "lane.json")["rows"][proof["row"]-1]
    trace = load(folder / pick["trace"])["steps"]
    q = np.asarray([x["measured_arm"] for x in trace[:e]])
    tcp = np.asarray([x["measured_tcp_xyz"] for x in trace[:e]])
    speed = np.r_[[np.inf]*2, np.linalg.norm(np.diff(tcp,axis=0),axis=1)*20.]
    context = causal_motion_context(tcp) if with_context else None
    values = np.full((e+1,len(MIN_SCALE)+(len(CONTEXT_SCALE) if with_context else 0)),np.nan)
    with np.load(record["file"],allow_pickle=False) as p:
        if not np.allclose(q, p["state"][1:e+1,:7], atol=1e-5, rtol=0):
            raise ValueError("Recorded TCP and image observations are not synchronized")
        depth, mask, k, poses = (p[key] for key in ("head_depth_raw_mm","head_mask","head_intrinsic_cv","head_cam2world_gl"))
        for t in range(2,e+1):
            try:
                stats = anchor_from_mask(depth[t],mask[t],k[t],poses[t])
                observed = features(*stats,tcp[t-1],trace[t-1]["measured_tcp_quat"],speed[t])
                values[t] = np.r_[observed,context[t-1]] if with_context else observed
            except ValueError:
                continue
    job = record["job"]
    return dict(group=(job["level"],job["column"]),sku=job["sku"],row=job["row"],close=e,features=values,speed=speed,
                actor=job["actor"],episode_sha256=proof["episode_sha256"],trace_sha256=proof["trace_sha256"],
                trace=trace[:e])


def sample_for_fit(records, *, include_early_stops=False):
    x, y = [], []
    for row in records:
        end = row["close"]
        if end < 22:
            raise ValueError("Approach is too short for disjoint training windows")
        far = np.unique(np.linspace(2,end-18,num=30,dtype=int))
        if include_early_stops:
            stopped = np.flatnonzero(row["speed"][2:end-17]<=MAX_READY_SPEED_M_S)+2
            if len(stopped):
                probe = np.linspace(0,len(stopped)-1,min(30,len(stopped)),dtype=int)
                far = np.union1d(far,stopped[probe])
        for ids, label in ((far,0),(np.arange(end-4,end+1),1)):
            valid = row["features"][ids]
            valid = valid[np.isfinite(valid).all(axis=1)]
            x.extend(valid)
            y.extend([label]*len(valid))
    return np.stack(x),np.asarray(y,dtype=int)


def audit(rebuilt, causal_context=False, include_early_stops=False):
    records = load(rebuilt/"training_manifest.json")["examples"]
    data = [episode(record,rebuilt/"collection",causal_context) for record in records]
    groups = sorted({r["group"] for r in data})
    output = []
    replay_candidates = []
    for group in groups:
        validation = [r for r in data if r["group"] == group]
        if sorted(r["row"] for r in validation) != [1,2,3]:
            raise ValueError("A group must cover all three original stock rows")
        params = fit_readiness(*sample_for_fit((r for r in data if r["group"] != group),
                                              include_early_stops=include_early_stops))
        centre, scale, theta = params
        for row in validation:
            scores = expit((row["features"]-centre)/scale @ theta[:-1] + theta[-1])
            gates = {}
            for confidence in (.85,.90,.95):
                for dwell in (3,5):
                    event = first_ready(scores,row["speed"],confidence,dwell)
                    gates[f"{confidence:.2f}/{dwell}"] = None if event is None else row["close"]-event
                    if event is not None and event > 0 and row["close"]-event > EARLY_MARGIN_TICKS:
                        pose = observed_pose_delta(row["trace"][event-1],row["trace"][-1])
                        replay_candidates.append(dict(sku=row["sku"],row=row["row"],actor=row["actor"],
                            source_episode_sha256=row["episode_sha256"],source_trace_sha256=row["trace_sha256"],
                            threshold=confidence,dwell=dwell,hypothetical_close_frame=event,
                            recorded_close_frame=row["close"],requires_physical_replay=True,**pose))
            output.append(dict(sku=row["sku"],row=row["row"],group=group,close_score=float(scores[-1])
                               if np.isfinite(scores[-1]) else None,trigger_steps_before_recorded_close=gates))
    counts = {}
    for k in output[0]["trigger_steps_before_recorded_close"]:
        counts[k] = dict(Counter("missed" if x is None else "earlier" if x>EARLY_MARGIN_TICKS else "within_six"
                                 for x in (row["trigger_steps_before_recorded_close"][k] for row in output)))
    return dict(leave_whole_column_out=len(groups),episodes=len(data),threshold_report=counts,records=output,
                causal_tcp_motion_context=causal_context,include_early_stops=include_early_stops,
                early_trigger_replay_candidates=replay_candidates,
                physics_executed=False,early_indicates_timing_difference_not_verified_unsafe=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuilt",type=Path,required=True)
    p.add_argument("--causal-context",action="store_true")
    p.add_argument("--include-early-stops",action="store_true")
    print(json.dumps(audit(**vars(p.parse_args())),indent=2))
