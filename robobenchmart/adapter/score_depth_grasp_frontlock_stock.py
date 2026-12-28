"""Independent offline stock-origin check. No truth is passed back to the tracker."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from audit_depth_grasp_frontlock import plan_xz, sha
from depth_grasp_frontlock import world_slot


def verify_steps(data,steps):
    commanded=np.array([f["command_arm"]+[f["command_gripper"]] for f in steps])
    measured=np.array([f["measured_arm"]+[f["measured_gripper"]] for f in steps])
    if (len(steps)!=len(data["action"]) or any(s["step"]!=i+1 for i,s in enumerate(steps))
            or not np.allclose(commanded,data["action"],atol=1e-6,rtol=0)
            or not np.allclose(measured[:-1],data["state"][1:],atol=1e-6,rtol=0)
            or not np.array_equal(data["phase"],[f["phase"] for f in steps])):
        raise ValueError("Actions, post-step feedback or phases do not align with pre-action images")


def score(folder,anchor):
    pred_file=folder/"frontlock_v1.json"
    pred=json.loads(pred_file.read_text())
    if pred["anchor_sha256"]!=sha(anchor) or pred["plan_sha256"]!=sha(folder/"planogram.json"):
        raise ValueError("Camera calibration changed")
    graph=json.loads((folder/"planogram.json").read_text())["graph"]
    donor=json.loads(anchor.read_text())
    rows=[]
    for r in pred["rows"]:
        trace_dir=folder/{"SportsDrinkPET":"sports_truth","TonicWaterCan":"tonic_truth"}[r["sku"]]
        lane_file=trace_dir/"lane.json"
        lane=json.loads(lane_file.read_text())
        pick=lane["rows"][r["row"]-1]
        episode=folder/f"ep_{r['episode']:03}.npz"
        if (lane["sku"]!=r["sku"] or lane["reset_after_start"] or not lane["completed_without_prior_row_disturbance"]
                or pick["row"]!=r["row"] or sha(episode)!=r["source_sha256"]
                or pick["recording"]["sha256"]!=r["source_sha256"]):
            raise ValueError("Scoring must match exact capture")
        trace_file=trace_dir/pick["trace"]
        steps=json.loads(trace_file.read_text())["steps"]
        with np.load(episode,allow_pickle=False) as data:
            verify_steps(data,steps)
        if len(steps)!=len(r["frames"]):
            raise ValueError("Missing scored frames")
        t=world_slot(donor["rows"][0]["initial_fingerprint"]["slot"],plan_xz(graph,donor["sku"]),
                     plan_xz(graph,r["sku"]))
        def plane(xyz):
            return ((np.asarray(xyz)-t[:3,3])@t[:3,:3])[:2]
        inventory=lane["initial_future_poses"]
        later=[s["actor"] for s in lane["rows"][r["row"]:]]
        if set(later)!=set(pick["future_pose_peaks_m_deg"]):
            raise ValueError("Wrong future inventory")
        if any(not (0<=d<=.002 and 0<=a<=2.) for d,a in pick["future_pose_peaks_m_deg"].values()):
            raise ValueError("Cannot bound stock origins")
        evidence=[]
        for i,f in enumerate(r["frames"]):
            if f["frame"]!=i:
                raise ValueError("Nonconsecutive prediction")
            # Row 2/3 initial actor may have shifted since the shelf was first loaded.
            pos=steps[i-1]["target_xyz"] if i else inventory[pick["actor"]][0]
            uncertainty=.002 if not i and r["row"]>1 else 0.
            h=f["fit_xy_radius_m"]
            label="no_observation"
            error=margin=None
            if h is not None:
                xy=np.asarray(h[:2])
                error=np.linalg.norm(plane(pos)-xy)+uncertainty
                if later:
                    d=min(np.linalg.norm(plane(inventory[name][0])-xy)
                          -pick["future_pose_peaks_m_deg"][name][0] for name in later)
                    margin=float((d-error)*1000)
                label=("target_consistent" if error<=.015 and (margin is None or margin>=15)
                       else "inconclusive")
            evidence.append(dict(frame=i,phase=f["phase"],mask_label=f["label"],spatial_label=label,
                                 target_xy_error_upper_mm=None if error is None else float(error*1000),
                                 rear_minus_target_lower_mm=margin))
        margins=[f["rear_minus_target_lower_mm"] for f in evidence if f["rear_minus_target_lower_mm"] is not None]
        rows.append(dict(sku=r["sku"],row=r["row"],episode=r["episode"],trace_sha256=sha(trace_file),
                         lane_sha256=sha(lane_file),n=len(steps),counts=dict(Counter(f["spatial_label"] for f in evidence)),
                         min_rear_margin_mm=min(margins) if margins else None,
                         max_xy_error_upper_mm=max((f["target_xy_error_upper_mm"] for f in evidence
                                                    if f["target_xy_error_upper_mm"] is not None),default=None),
                         frames=evidence))
    return dict(protocol="posthoc_planar_stock_origin_check_v1",source_predictions_sha256=sha(pred_file),
                meaning="XY trunk centre versus actor origin, not a grasp point or 3D fit; no later stock at row 3",
                rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("anchor",type=Path)
    a=p.parse_args()
    result=score(a.folder,a.anchor)
    with (a.folder/"frontlock_v1_stock_audit.json").open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False)
    print([(r["sku"],r["row"],r["counts"],r["min_rear_margin_mm"]) for r in result["rows"]])
