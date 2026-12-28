"""Read already accepted handoff lanes, separating policy replay from expert labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from assemble_depth_grasp_cohort import validate_episode
from depth_grasp_corrective_view import check_handoff_record
from depth_grasp_recovery_prefix import LATE_HANDOFF_COLLECTION, POSE_COLLECTION, prefix_steps
from align_depth_grasp_opening import OPENING_STEPS
from depth_grasp_target_anchor import digest, load
from verify_depth_grasp_lane_evidence import verify_pass


def handoff_budget(previous, last, commands):
    q=np.vstack([previous,last,commands]).astype(float)
    if q.ndim!=2 or q.shape[1]!=7 or q.shape[0]<6 or not np.isfinite(q).all():
        raise ValueError("Expected a finite arm handoff with a real incoming command history")
    speed=np.diff(q,axis=0)*20.
    accel=np.diff(speed,axis=0)*20.
    return dict(incoming_motion_rad_s=float(np.abs(speed[0]).max()),
                execution_velocity_rad_s=float(np.abs(speed[1:]).max()),
                execution_acceleration_rad_s2=float(np.abs(accel).max()))


def compare_archived(old,current):
    if old["actor"]!=current["actor"] or old["accepted"]!=current["accepted"]:
        raise ValueError("New handoff changed the historical candidate cohort")
    if current["accepted"] and (
            [x["sha256"] for x in old["replayed_rows"]]!=[x["sha256"] for x in current["replayed_rows"]]
            or old["recordings"][2]["sha256"]!=current["recordings"][2]["sha256"]
            or current["replayed_first_handoff"]["base_sha256"]!=old["recordings"][0]["sha256"]):
        raise ValueError("Handoff recording changed a historical expert tail")


def audit(rebuilt,capture,reference=None):
    p=load(capture/"protocol.json")
    if (p["protocol"] not in (LATE_HANDOFF_COLLECTION,POSE_COLLECTION)
            or p["manifest_sha256"]!=digest(rebuilt/"training_manifest.json")):
        raise ValueError("Capture is not the bounded handoff view of the fixed scene")
    limits=dict(maximum_future_translation_m=.002,maximum_future_rotation_deg=2.,maximum_base_rotation_deg=1.)
    lanes={lane[0]["actor"]:lane for lane in load(rebuilt/"collection/protocol.json")["lanes"]}
    found=load(capture/"summary.json") if (capture/"summary.json").is_file() else []
    planned=[r for r in p["rows"] if r["status"]=="requires_physical_recheck"]
    if reference is not None:
        frozen=load(reference/"finished.json")
        index=load(reference/"verified_corrective_examples.json")
        if (p["protocol"]!=LATE_HANDOFF_COLLECTION
                or frozen["training_view_sha256"]!=digest(reference/"verified_corrective_examples.json")
                or index["summary_sha256"]!=digest(reference/"summary.json")
                or index["source_protocol_sha256"]!=digest(reference/"protocol.json")):
            raise ValueError("Historical expert view is not sealed")
        older=load(reference/"summary.json")
        if not frozen["attempted"]==len(planned)==len(older):
            raise ValueError("Historical expert view has different candidate coverage")
        for old,current in zip(older[:len(found)],found,strict=True):
            compare_archived(old,current)
    rows=[]
    for rec,candidate in zip(found,planned[:len(found)],strict=True):
        if rec["actor"]!=candidate["actor"]:
            raise ValueError("Unexpected candidate in capture results")
        if not rec["accepted"]:
            continue
        lane=lanes[rec["actor"]]
        folder=capture/f"level_{lane[0]['level']}_column_{lane[0]['column']:02d}"
        if load(folder/"acceptance.json")!=rec:
            raise ValueError("Lane acceptance proof changed")
        taken=load(folder/"lane.json")
        physical=verify_pass(folder,lane,taken,limits)
        original=taken["rows"][0]["recording"]
        step_count=prefix_steps(candidate)
        logged=load(folder/taken["rows"][0]["trace"])["preparation"]
        proof=rec["replay"]["verified_recovery_handoff"]
        n=proof["brake_ticks"]+proof["settle_ticks"]
        if (logged[:step_count]!=candidate["expected_frames"] or len(logged)!=step_count+n
                or rec["replay"]["verified_recovery_transition_steps"]!=step_count
                or [r["actor"] for r in rec["replayed_rows"]]!=[j["actor"] for j in lane]):
            raise ValueError("Handoff is not bound to identical measured source actions and the certified lane")
        base=folder/"episodes"/original["file"]
        if digest(base)!=original["sha256"]:
            raise ValueError("Expert tail changed")
        first=rec["recordings"][0]
        file=Path(first["file"])
        if digest(file)!=first["sha256"] or first["frames"]!=original["frames"]+n:
            raise ValueError("Handoff output contains an unexpected frame count or digest")
        validate_episode(first,file)
        check_handoff_record(file,base,n)
        for i in (1,2):
            original=taken["rows"][i]["recording"]
            proof_row=rec["replayed_rows"][i]
            target=rec["recordings"][i]
            src=folder/"episodes"/original["file"]
            raw_sha=digest(src)
            dst=Path(target["file"])
            extra=OPENING_STEPS if i==2 else 0
            if (not raw_sha==original["sha256"]==proof_row["sha256"]
                    or digest(dst)!=target["sha256"] or target["frames"]!=original["frames"]+extra):
                raise ValueError("A later-row recording changed its independently replayed trajectory")
            validate_episode(target,dst)
            if i==2:
                check_handoff_record(dst,src,OPENING_STEPS)
            elif target["sha256"]!=raw_sha:
                raise ValueError("Second-row record was not preserved byte for byte")
        with np.load(file,allow_pickle=False) as a:
            if not np.array_equal(a["action"][:n],np.asarray(
                [[*r["command_arm"],r["command_gripper"]] for r in logged[step_count:]],dtype=np.float32)):
                raise ValueError("Handoff frame labels do not match the replayed corrective commands")
            dynamics=handoff_budget(logged[step_count-2]["command_arm"],
                                    logged[step_count-1]["command_arm"],a["action"][:n,:7])
        if dynamics["execution_velocity_rad_s"]>.90002 or dynamics["execution_acceleration_rad_s2"]>2.5005:
            raise ValueError("Verified corrective labels violate the actual incoming motion limits")
        rows.append(dict(sku=candidate["sku"],context_steps=step_count,expert_handoff_steps=n,
                         physical=physical,**dynamics))
    return dict(planned=len(planned),completed_attempts=len(found),verified_lanes=len(rows),rows=rows,
                matched_archived_expert_view=reference is not None,
                terminal=(capture/"finished.json").is_file())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture",type=Path,required=True)
    parser.add_argument("--rebuilt",type=Path,required=True)
    parser.add_argument("--reference",type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())),indent=2))
