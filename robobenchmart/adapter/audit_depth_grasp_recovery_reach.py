"""Check if a new rollout encounters the physical states used for corrective training."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_depth_grasp_pose_coverage import relative_position, unit_quat
from audit_depth_grasp_pose_progress import audit as capture_progress, measured_state
from audit_depth_grasp_rollout_comparison import audit as verify_rollout
from depth_grasp_target_anchor import digest, load
from verify_depth_grasp_lane_evidence import rotation_deg


def compare_endpoint(reference, frames):
    """Match the original physical state *before* the supervised brake, not the expert grasp."""
    if len(reference)<2 or any([x["step"] for x in seq]!=list(range(1,len(seq)+1)) for seq in (reference,frames)):
        raise ValueError("Recovery comparison needs contiguous actual control steps")
    prev,stop=reference[-2:]
    q=measured_state(stop)
    v=(q[:7]-measured_state(prev)[:7])*20
    point=relative_position(stop)
    rot=unit_quat(stop)
    matches=[]
    for a,b in zip(frames,frames[1:]):
        if any(not x["completed_guard_step"] or x["contacts"] or not x["event"]
                or x["event"]["held"] or x["event"]["target_neighbor_contact"] for x in (a,b)):
            continue
        measured=measured_state(b)
        velocity=(measured[:7]-measured_state(a)[:7])*20
        angle=np.abs(measured[:7]-q[:7])
        matches.append(dict(step=b["step"],joint_rms_rad=float(np.sqrt(np.mean(angle**2))),
                            max_joint_rad=float(angle.max()),max_joint_speed_gap_rad_s=float(np.abs(velocity-v).max()),
                            tool_to_target_gap_mm=float(1000*np.linalg.norm(relative_position(b)-point)),
                            tool_orientation_gap_deg=rotation_deg(unit_quat(b),rot),
                            gripper_gap_mm=float(1000*abs(measured[7]-q[7]))))
    return dict(eligible_steps=len(matches),same_step=next((x for x in matches if x["step"]==stop["step"]),None),
                nearest_joints=min(matches,key=lambda x:x["joint_rms_rad"],default=None),
                nearest_tool_position=min(matches,key=lambda x:x["tool_to_target_gap_mm"],default=None))


def audit(capture,rebuilt,comparison):
    source=capture_progress(capture,rebuilt)
    checked=verify_rollout(comparison)
    protocol=load(comparison/"protocol.json")
    if (not source["sealed"] or not source["verified"]
            or protocol["pose_corrective_view_sha256"]!=digest(capture/"verified_corrective_examples.json")
            or protocol["learned_policy_uses_simulator_planning_geometry"]):
        raise ValueError("Comparison did not use the exact verified pose-recovery view")
    accepted={x["actor"] for x in source["cases"] if x["stage"]=="verified"}
    candidates={x["actor"]:x for x in load(capture/"protocol.json")["rows"] if x["actor"] in accepted}
    result=[]
    done=checked["counts"].get("completed",0)
    for lane in protocol["lanes"][:done]:
        job=lane[0]
        if job["actor"] not in accepted:
            continue
        candidate=candidates[job["actor"]]
        path=comparison/"learned"
        trial=load(path/f"level_{job['level']}_column_{job['column']:02d}.json")
        if trial["reset_after_start"] or not trial["rows"]:
            continue
        first=trial["rows"][0]
        item=dict(sku=job["sku"],held_exit=first["held_clear"],candidate_step=candidate["prefix_steps"],
                  exact_initial_fingerprint=first["initial_fingerprint"]==candidate["initial_fingerprint"])
        if first["actor"]!=candidate["actor"] or first["row"]!=1:
            raise ValueError("Current rollout selected a different actor")
        if item["exact_initial_fingerprint"]:
            trace=load(path/first["trace"])
            if trace["preparation"] or trace.get("between_pick_transition"):
                raise ValueError("Rollout contains unpaired moves before the selected pick")
            item.update(compare_endpoint(candidate["expected_frames"],trace["steps"]))
        result.append(item)
    return dict(columns=done,terminal=checked["terminal"],rows=result,simulator_actions_executed=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("capture","rebuilt","comparison"):
        p.add_argument("--"+arg,type=Path,required=True)
    print(json.dumps(audit(**vars(p.parse_args())),indent=2))
