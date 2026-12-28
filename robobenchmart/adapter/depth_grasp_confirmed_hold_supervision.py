"""Bind train-only arm stabilization targets to observed, replayed grasp holds."""

from pathlib import Path

import numpy as np
import torch

from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_target_anchor import digest, load


CONFIRMED_HOLD_SUPERVISION = "verified_confirmed_grasp_arm_hold_prefix_v1"
HOLD_TICKS = 8
CONFIRM_TICKS = 6


def match_hold_labels(steps, actions):
    """Map the first complete, stable physical grasp to the actual recorded targets."""
    actions = np.asarray(actions)
    if (actions.ndim!=2 or actions.shape[1]!=8 or not np.isfinite(actions).all()
            or [f["step"] for f in steps]!=list(range(1,len(steps)+1))):
        raise ValueError("Hold supervision needs finite targets and contiguous physical evidence")
    def held(frame):
        event = frame.get("event")
        return (frame["completed_guard_step"] and not frame["contacts"] and event and event["held"]
                and not event["target_neighbor_contact"])

    streak = 0
    for i,frame in enumerate(steps):
        streak=streak+1 if held(frame) else 0
        if streak==CONFIRM_TICKS:
            break
    else:
        raise ValueError("No physically confirmed grasp in certified recording")
    window = steps[i:i+HOLD_TICKS+1]
    if len(window)!=HOLD_TICKS+1 or not all(map(held,window)):
        raise ValueError("Missing protected hold measurements immediately after confirmation")
    logged = np.asarray([f["command_arm"]+[f["command_gripper"]] for f in window],dtype=actions.dtype)
    if (logged.shape!=(HOLD_TICKS+1,8) or not np.isfinite(logged).all()
            or not np.array_equal(logged[1:,:7], np.repeat(logged[:1,:7],HOLD_TICKS,axis=0))):
        raise ValueError("Post-grasp specialist targets must hold the commanded arm pose")
    first = len(actions)-len(steps)+i+1
    if first<1 or first+HOLD_TICKS>len(actions) or not np.array_equal(actions[first-1:first+HOLD_TICKS],logged):
        raise ValueError("Physical hold window does not match the exact synchronized training labels")
    return first


def hold_weights(length, first):
    """Weight physical ticks once, only from observations inside the confirmed hold."""
    if type(first) is not int or not 1<=first<=length-HOLD_TICKS:
        raise ValueError("Planned hold is outside the recorded labels")
    n = EXECUTION_CHUNK
    observation = np.arange(length)[:,None]
    k = observation+np.arange(n)[None,:]-first
    included = (observation>=first)&(k>=0)&(k<HOLD_TICKS)
    return (included/np.clip(k+1,1,n)).astype(np.float32)


def certified_sources(groups):
    """Pairs of (already verified records, physical journal root), in training order."""
    result = []
    for records,root in groups:
        for record in records:
            j = record["job"]
            if j["split"]!="train":
                raise ValueError("Hold supervision cannot use held-out observations")
            lane_dir = root/f"level_{j['level']}_column_{j['column']:02d}"
            lane_path = lane_dir/"lane.json"
            lane = load(lane_path)
            row = lane["rows"][j["row"]-1]
            if (lane["reset_after_start"] or not lane["completed_without_prior_row_disturbance"]
                    or row["actor"]!=j["actor"] or row["row"]!=j["row"] or not row["held_clear"]
                    or row.get("context_only") or Path(row["trace"]).name!=row["trace"]):
                raise ValueError("Hold targets require the original accepted physical instance and sequence")
            trace = lane_dir/row["trace"]
            label = Path(record["file"])
            if digest(label)!=record["sha256"]:
                raise ValueError("Certified training file changed")
            with np.load(label,allow_pickle=False) as f:
                first = match_hold_labels(load(trace)["steps"],f["action"])
                length = len(f["action"])
            w = hold_weights(length,first)
            result.append(dict(episode=j["id"],source_sha256=record["sha256"],lane_sha256=digest(lane_path),
                               trace_sha256=digest(trace),first_frame=first,frames=length,
                               unique_hold_ticks=HOLD_TICKS,executed_prefix_positions=int(np.count_nonzero(w))))
    if not result or len({x["episode"] for x in result})!=len(result):
        raise ValueError("Missing or duplicate hold-supervised source episodes")
    return result


def cohort_sources(rebuilt, original, recovery, suffix, early_root, late_root, successor_root):
    groups = [(original, rebuilt/"collection")]
    roots = [p.resolve(strict=True) for p in (early_root,late_root)]
    for record in recovery:
        path = Path(record["file"]).resolve(strict=True)
        matches = [root for root in roots if path.is_relative_to(root)]
        if len(matches)!=1:
            raise ValueError("Recovery hold must bind to exactly one physical trace directory")
        groups.append(([record],matches[0]))
    groups.append((suffix,successor_root))
    return certified_sources(groups)


class ConfirmedHoldView(torch.utils.data.Dataset):
    def __init__(self,dataset,records,receipt):
        if len(records)!=len(receipt) or len(dataset.episodes)!=len(records):
            raise ValueError("Confirmed hold sources must cover the unchanged training cohort")
        self.dataset = dataset
        self.weights = []
        for episode,record,target in zip(dataset.episodes,records,receipt,strict=True):
            if (target["episode"]!=record["job"]["id"] or target["source_sha256"]!=record["sha256"]
                    or len(episode["action"])!=target["frames"]):
                raise ValueError("Hold receipt changed training order, source, or frame count")
            labels = Path(record["file"])
            if digest(labels)!=target["source_sha256"]:
                raise ValueError("Training data changed after hold verification")
            with np.load(labels,allow_pickle=False) as data:
                if not np.array_equal(data["action"],episode["action"]):
                    raise ValueError("Loaded training actions differ from certified hold targets")
            self.weights.append(hold_weights(target["frames"],target["first_frame"]))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self,index):
        episode,frame = self.dataset.items[index]
        return (*self.dataset[index],torch.from_numpy(self.weights[episode][frame]))
