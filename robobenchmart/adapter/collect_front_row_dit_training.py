"""Reconstruct synchronized model observations for verified front-row expert actions."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import os

import numpy as np
import torch
import evaluate_depth_grasp_front_stop as front
import evaluate_depth_grasp_lateral_spacing as base
import run_depth_grasp_front_stop_vision as vision
from train_depth_grasp_dit import depth_input, state_input

REBUILT = Path("/work/storage/depth/depth_grasp_pilot50_rebuilt_fixed_scene_v02/comparison")
CAMERA_FIELDS = ("head_depth_fused_mm", "head_valid_raw", "head_valid_fused", "head_mask",
                 "wrist_depth_fused_mm", "wrist_valid_raw", "wrist_valid_fused")


def capture_episode(sim, env, actors, origin, tray, *, expert, path, record, case, trial, offset, **options):
    obs, target, shelf, slot, body, arrival, job = actors
    if job["row"] != 1 or path.exists():
        raise ValueError("Expected a fresh first-row episode")
    original = sim.Capture
    stored = []
    indices = {}
    def observe(cap, q, g):
        action = np.asarray([*q, g], dtype=np.float32)
        data = cap.read(action)
        assert np.allclose(data["state"][:7], sim.collect.arm_state(cap.unwrapped, cap.joint_names)[:7])
        frame = {k: data[k].copy() for k in ("state", "slot_in_arm")}
        frame.update(action=action, phase=np.uint8(cap.phase))
        for key in CAMERA_FIELDS:
            arr = data[key]
            if arr.shape not in indices:
                h,w = arr.shape
                indices[arr.shape] = np.ix_(np.arange(96)*h//96,np.arange(96)*w//96)
            frame[key] = arr[indices[arr.shape]]
        if not stored:
            full = {k:np.asarray([v]) for k,v in data.items()}
            small = {k:np.asarray([v]) for k,v in frame.items()}
            assert all(torch.equal(depth_input(full,0,side), depth_input(small,0,side)) for side in ("head","wrist"))
            assert np.array_equal(state_input(full,0),state_input(small,0)) and data["head_mask"].any()
        stored.append(frame)
    class Recorder(original):
        def tick(self, q, g):
            observe(self,q,g)
            return super().tick(q,g)
    if record is None:
        sim.Capture = Recorder
        try:
            result = expert(sim, env, actors, origin, tray, **options)
        finally:
            sim.Capture = original
        trace = original.trace
    else:
        trace_file,expected = record
        if base.digest(trace_file) != expected:
            raise ValueError("Archived trace hash differs")
        archived = base.read(trace_file)
        with Recorder(env, obs, target, shelf, slot, retain_frames=False, body_target=body) as cap:
            cap.origin = origin.copy()
            cap.register_rear(job)
            for tick in archived:
                cap.phase=tick["phase"]
                cap.tick(np.asarray(tick["command_arm"]), tick["command_gripper"])
                if cap.trace[-1] != tick:
                    keys=[key for key in tick if cap.trace[-1].get(key)!=tick[key]]
                    raise ValueError(f"Archived physical step {tick['step']} mismatch: {keys}")
            trace=cap.trace
        result=dict(held_clear=True,reached_grasp=True,error=None,end_reason="held_clear")
    if not result["held_clear"]:
        return result
    phases=[x["phase"] for x in trace]
    close=[x for x in trace if x["phase"]==1]
    if (len(trace)!=len(stored) or sorted(set(phases))!=[0,1,2] or sorted(phases)!=phases
        or len(close)!=14 or not all(x["event"]["held"] for x in close[-6:])
        or not all(x["completed_guard_step"] and not x["contacts"] and
                   (x["command_gripper"]>=.5 if x["phase"]==0 else x["command_gripper"]==-1.) for x in trace)
        or not all(x["event"]["held"] and not x["event"]["target_neighbor_contact"] and x["event"]["clearance_m"]>=.017 for x in trace[-6:])):
        raise ValueError("Incomplete or inconsistent expert action sequence")
    arrays={k:np.stack([f[k] for f in stored]) for k in stored[0]}
    assert arrays["state"].shape==(len(trace),8) and np.isfinite(arrays["action"]).all()
    temp=path.with_suffix(".partial")
    with temp.open("wb") as stream:
        np.savez_compressed(stream,**arrays)
    os.replace(temp,path)
    base.save(path.with_suffix(".json"),dict(case=case,sku=job["sku"],trial=trial,offset_m=offset,
        split="train" if record else "validation",row=1,frames=len(trace),sha256=base.digest(path),
        trace_sha256=record[1] if record else None))
    print(f"EXPORTED {case} {trial} {len(trace)}",flush=True)
    return result


def collect(out, slot, resume, **ctx):
    audit=base.read(out/"audit.json")
    archive=Path(audit["source"])
    original=vision.visual_pick
    offsets=front.trial_offsets(55)
    for case in audit["selected"]:
        directory=out/"episodes"/case
        directory.mkdir(parents=True,exist_ok=True)
        indices=[i for i in range(1,56) if (i-1)%2==slot and not (directory/f"{i:02}.json").exists()]
        if not indices:
            continue
        jobdir=archive/"jobs/vision"/case
        verified=base.read(jobdir/"verified.json")
        by_trial={r["trial"]:r for r in verified["trials"]}
        attempt=jobdir/by_trial[1]["source_attempt"]
        p=base.read(attempt/"protocol.json")
        sequence=iter(indices)
        def expert(sim,env,actors,origin,tray,**kw):
            trial=next(sequence)
            rec=None
            if trial<=50:
                row=by_trial[trial]
                assert row["held_clear"] and row["initial_lateral_offset_m"]==offsets[trial-1]
                rec=((jobdir/row["source_attempt"]/row["result"]).with_name("trace.json"),row["trace_sha256"])
            return capture_episode(sim,env,actors,origin,tray,expert=original,
                path=directory/f"{trial:02}.npz",record=rec,case=case,trial=trial,offset=offsets[trial-1],**kw)
        vision.visual_pick=expert
        dest=out/f"capture_{slot}_{resume}"/case
        dest.mkdir(parents=True)
        try:
            front.run(dest,[case],["vision"],55,p["vision_profile"],p["seed_policy"],False,False,False,
                p["guided_front_dock"],p["retract_occupied_start"],indices,0,p["lateral_observation_step"],
                p["settle_extra_ticks"],p["low_guide"],0,p["observe_on_read"],p["latch_window"],
                p["grippy_dock"],p["guide_lit"],**ctx)
        finally:
            vision.visual_pick=original
        rows=base.read(dest/"results.json")[case]["vision"]
        errors=[(x["trial"],x["stop"]) for x in rows if not x["held_clear"]]
        if errors:
            raise RuntimeError(f"{case}: {errors[:4]}")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path);p.add_argument("slot",type=int);p.add_argument("attempt")
    a=p.parse_args()
    torch.set_num_threads(1)
    with front.isolated_runtime_scenes(a.out/f"runtime_{a.slot}"):
        base.evaluate(a.out,REBUILT,depth_trial=partial(collect,a.out,a.slot,a.attempt))
