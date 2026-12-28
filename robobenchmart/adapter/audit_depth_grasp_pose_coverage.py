"""Check whether closed-loop reaches a known physical grasp pose before its own closure."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_depth_grasp_rollout_comparison import audit
from depth_grasp_target_anchor import load


POSITION_WINDOW_MM=20.
ORIENTATION_WINDOW_DEG=12.


def first_confirmed_hold(frames):
    run=0
    for i,f in enumerate(frames):
        ev=f.get("event")
        run=run+1 if f["completed_guard_step"] and ev and ev["held"] and not f["contacts"] else 0
        if run==6:
            return frames[i+1-run]
    return None


def relative_position(f):
    tcp=np.asarray(f["measured_tcp_xyz"],dtype=float)
    target=np.asarray(f["target_xyz"],dtype=float)
    if tcp.shape!=(3,) or target.shape!=(3,) or not np.isfinite(np.r_[tcp,target]).all():
        raise ValueError("Invalid measured tool and instance positions")
    return tcp-target


def unit_quat(f):
    q=np.asarray(f["measured_tcp_quat"],dtype=float)
    norm=np.linalg.norm(q)
    if q.shape!=(4,) or not np.isfinite(q).all() or not np.isfinite(norm) or norm<=0.:
        raise ValueError("Invalid measured tool orientation")
    return q/norm


def slot_axes(slot):
    s=np.asarray(slot,dtype=float)
    if s.shape!=(4,4) or not np.isfinite(s).all():
        raise ValueError("Invalid shelf coordinate reference")
    axes=s[:3,:3]
    if not np.allclose(axes.T@axes,np.eye(3),rtol=0,atol=1e-5) or np.linalg.det(axes)<=0.:
        raise ValueError("Shelf coordinates must be a rigid right-handed transform")
    return axes


def pose_coverage(geometry,learned,slot):
    basis=slot_axes(slot)
    event=first_confirmed_hold(geometry)
    if event is None:
        raise ValueError("Expected a physically verified hold in the paired reference")
    point=relative_position(event)
    rotation=unit_quat(event)
    observations=[]
    for f in learned:
        if not f["completed_guard_step"] or not f["event"]:
            continue
        error=1000.*basis.T@(relative_position(f)-point)
        q=unit_quat(f)
        a,b=sorted((np.linalg.norm(q-rotation),np.linalg.norm(q+rotation)))
        angle=float(np.degrees(4*np.arctan2(a,b)))
        dist=float(np.linalg.norm(error))
        observations.append(dict(step=f["step"],offset_shelf_mm=error.tolist(),distance_mm=dist,
             orientation_error_deg=angle,grip_command=float(f["command_gripper"]),near_position=dist<=POSITION_WINDOW_MM,
             near_orientation=angle<=ORIENTATION_WINDOW_DEG,holding=f["event"]["held"]))
    if not observations:
        return dict(reference_hold_step=event["step"],diagnostic_status="no_live_observation")
    close=next((x for x in observations if x["grip_command"]<-.5),None)
    near_point=[x for x in observations if x["near_position"]]
    near_both=[x for x in near_point if x["near_orientation"]]
    if any(x["grip_command"]<-.5 for x in near_both):
        reason="near_pose_with_strong_close"
    elif near_both:
        reason="near_pose_without_strong_close"
    elif near_point:
        reason="near_position_orientation_unmatched"
    else:
        reason="never_near_reference_position"
    return dict(reference_hold_step=event["step"],diagnostic_status=reason,first_strong_close=close,
                closest_position=min(observations,key=lambda x:(x["distance_mm"],x["step"])),
                nearest_simultaneous_pose=min(observations,key=lambda x:(
                   max(x["distance_mm"]/POSITION_WINDOW_MM,x["orientation_error_deg"]/ORIENTATION_WINDOW_DEG),x["step"])),
                steps_near_both=len(near_both),steps_near_both_closed=sum(x["grip_command"]<-.5 for x in near_both))


def compare(root, *, fit=None):
    provenance=audit(root,fit=fit)
    protocol=load(root/"protocol.json")
    done=provenance["counts"].get("completed",0)
    summaries=[]
    for lane in protocol["lanes"][:done]:
        job=lane[0]
        leaf=f"level_{job['level']}_column_{job['column']:02d}.json"
        folder_a,folder_b=root/"geometry",root/"learned"
        a,b=(load(d/leaf) for d in (folder_a,folder_b))
        if any(d["reset_after_start"] for d in (a,b)):
            raise ValueError("Pose comparison cannot use a reset after start")
        info=dict(sku=job["sku"],diagnostic_status="no_successful_matched_geometry_reference")
        summaries.append(info)
        if not (a["rows"] and a["rows"][0]["held_clear"] and b["rows"]):
            continue
        a,b=a["rows"][0],b["rows"][0]
        if (job["actor"]!=a["actor"] or job["actor"]!=b["actor"]
                or (a["row"],b["row"])!=(1,1)):
            raise ValueError("Reference and learned approach selected different actors")
        if a["initial_fingerprint"] is None or a["initial_fingerprint"]!=b["initial_fingerprint"]:
            continue
        paths=[load(d/p["trace"]) for d,p in ((folder_a,a),(folder_b,b))]
        if any(t["preparation"] or t.get("between_pick_transition") for t in paths):
            raise ValueError("Paired first pick changed the setup")
        info.update(pose_coverage(paths[0]["steps"],paths[1]["steps"],a["initial_fingerprint"]["slot"]))
        info["learned_first_held_clear"]=b["held_clear"]
    return dict(checkpoint=provenance["checked_weight_sha256"],columns=done,
                counts=dict(Counter(x["diagnostic_status"] for x in summaries)),
                illustrative_window_mm=POSITION_WINDOW_MM,illustrative_window_deg=ORIENTATION_WINDOW_DEG,
                interpretation="single verified reference pose, not the full feasible grasp set",
                sim_actions_executed=0,cases=summaries)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comparison",type=Path,required=True)
    p.add_argument("--fit",type=Path,help="Original fit directory for an isolated reevaluation")
    args=p.parse_args()
    print(json.dumps(compare(args.comparison,fit=args.fit),indent=2))
