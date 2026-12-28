"""Separate early timing shifts from joint-path error in verified archived replays."""

import argparse
import json
from pathlib import Path

import numpy as np

from depth_grasp_target_anchor import digest, load


ARMS = 7
PREFIX = 60
LABELS = ("previous_39", "replay_screened")


def compare_approaches(expert, predicted):
    expert, predicted = np.asarray(expert, dtype=float), np.asarray(predicted, dtype=float)
    if (expert.ndim != 2 or predicted.ndim != 2 or expert.shape[1] != ARMS or predicted.shape[1] != ARMS
            or not 0 < len(predicted) <= len(expert) or not np.isfinite(expert).all()
            or not np.isfinite(predicted).all()):
        raise ValueError("Expected a finite fixed-length prediction and a complete precontact expert path")
    size = len(predicted)
    errors = np.asarray([np.abs(predicted - expert[k:k+size]).mean() for k in range(len(expert)-size+1)])
    best = int(errors.argmin())
    above = predicted - expert.max(axis=0)
    below = expert.min(axis=0) - predicted
    outside = np.maximum(np.maximum(above, below), 0.)
    return dict(same_step_mae_rad=float(errors[0]), best_shifted_mae_rad=float(errors[best]),
                expert_shift_steps=best, outside_expert_approach_by_joint_rad=outside.max(axis=0).tolist())


def project_onto_path(expert, predicted, *, dimensions=ARMS):
    """Return each observed progress coordinate and distance to a reference polyline."""
    expert,predicted=(np.asarray(x,dtype=float) for x in (expert,predicted))
    if (type(dimensions) is not int or dimensions<1
            or expert.ndim!=2 or expert.shape[1]!=dimensions or len(expert)<2
            or predicted.ndim!=2 or predicted.shape[1]!=dimensions or not len(predicted)
            or not np.isfinite(expert).all() or not np.isfinite(predicted).all()):
        raise ValueError("Need finite paths of the declared dimension to measure geometric deviation")
    segments=np.diff(expert,axis=0)
    norm2=np.einsum("ij,ij->i",segments,segments)
    offset=predicted[:,None,:]-expert[None,:-1,:]
    along=np.einsum("nji,ji->nj",offset,segments)
    fraction=np.divide(along,norm2,out=np.zeros_like(along),where=norm2>0.)
    fraction=np.clip(fraction,0.,1.)
    residual=offset-fraction[...,None]*segments
    costs=np.mean(residual**2,axis=2)
    frame=np.arange(len(predicted))
    nearest=np.argmin(costs,axis=1)
    arc=np.sqrt(norm2)
    cumulative=np.r_[0.,np.cumsum(arc)]
    projected=cumulative[nearest]+fraction[frame,nearest]*arc[nearest]
    return projected,np.sqrt(costs[frame,nearest]),cumulative


def project_approach(expert, predicted, *, replan_chunk=None):
    """Lower-bound geometric error without assuming the same timing or monotone progress."""
    expert,predicted=(np.asarray(x,dtype=float) for x in (expert,predicted))
    projected,distance,cumulative=project_onto_path(expert,predicted)
    if len(predicted)>len(expert):
        raise ValueError("Same-step path error needs the full reference prefix")
    reference_arc=float(cumulative[len(predicted)-1])
    backward=np.maximum(-np.diff(projected),0.)
    result=dict(
        nearest_path_rms_rad=float(np.sqrt(np.square(distance).mean())),
        same_step_rms_rad=float(np.sqrt(np.mean((expert[:len(predicted)]-predicted)**2))),
        expert_arc_at_last_step_rad=reference_arc,
        projected_arc_at_last_step_rad=float(projected[-1]),
        largest_projected_arc_rad=float(projected.max()),
        backward_projected_steps=int(np.count_nonzero(backward>1e-6)),
        projected_backward_travel_rad=float(backward.sum()))
    if replan_chunk is not None:
        if not isinstance(replan_chunk,int) or replan_chunk<2:
            raise ValueError("A replan chunk needs both boundary and intra-chunk steps")
        # Samples are taken after issuing zero-based steps. The first new chunk
        # therefore begins at index chunk, not at the last old step.
        boundary=np.arange(1,len(projected))%replan_chunk==0
        result["replan_backwards"]={}
        for label,where in (("boundary",boundary),("within",~boundary)):
            selected=backward[where]
            result["replan_backwards"][label]=dict(intervals=len(selected),
                steps_at_least_1mrad=int(np.count_nonzero(selected>=.001)),
                travel_rad=float(selected.sum()))
    return result


def audit(data, comparison, replays):
    proof = load(replays / "protocol.json")
    if (digest(data / "progress.json") != proof["split_sha256"]
            or digest(comparison / "protocol.json") != proof["source_protocol_sha256"]):
        raise ValueError("Replay source or archived dataset has changed")
    jobs = {r["job"]["id"]: r for r in load(data / "progress.json")}
    groups = {}
    for r in load(replays / "summary.json"):
        if r["matched_recorded_prefix"] and r.get("covered_full_60_steps"):
            key = r["id"], r["label"]
            if key in groups:
                raise ValueError("Duplicate replay result")
            groups[key] = r
    ids = sorted(i for i in jobs if all((i, label) in groups for label in LABELS))
    rows = []
    for i in ids:
        r = jobs[i]
        path = data / r["file"]
        if r["status"] != "accepted" or r["job"]["split"] != "validation" or digest(path) != r["sha256"]:
            raise ValueError("Paired result does not refer to a verified held-out recording")
        with np.load(path, allow_pickle=False) as z:
            boundary = int(np.flatnonzero(z["phase"] != 0)[0])
            joint = z["action"][:boundary, :ARMS]
            start = np.flatnonzero(np.abs(joint - joint[0]).max(axis=1) > 1e-5)
            wait = int(start[0]) if start.size else boundary
            for label in LABELS:
                f = comparison / f"archived_{i:03d}_{label}.json"
                if digest(f) != proof["source_files"][f.name]:
                    raise ValueError("Saved rollout commands changed after verification")
                trial = load(f)
                frames = trial["frames"][:PREFIX]
                if (trial["result"]["actor"] != r["job"]["actor"] or len(frames) != PREFIX
                        or any(not x["completed_guard_step"] or x["phase"] != 0 or x["step"] != t
                               for t, x in enumerate(frames, 1))):
                    raise ValueError("Paired rollout lacks the full guard-accepted precontact prefix")
                rows.append(dict(id=i, label=label, expert_hold_steps=wait, expert_closing_index=boundary,
                                 **compare_approaches(joint, [x["command_arm"] for x in frames])))
    return dict(paired_recordings=len(ids), prefix_steps=PREFIX, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "comparison", "replays"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
