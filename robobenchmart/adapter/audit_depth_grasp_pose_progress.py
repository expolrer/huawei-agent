"""Read completed receipts from a pose-recovery capture without promoting its data."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_depth_grasp_successor_starts import arm_vector, carried_state, pose_gap
from capture_depth_grasp_recovery import accepted_records
from depth_grasp_corrective_view import check_handoff_record
from depth_grasp_recovery_prefix import POSE_COLLECTION, prefix_steps
from depth_grasp_target_anchor import digest, load
from verify_depth_grasp_lane_evidence import verify_pass


LIMITS=dict(maximum_future_translation_m=.002,maximum_future_rotation_deg=2.,maximum_base_rotation_deg=1.)


def completed_prefix(plan, summary):
    expected=[r["actor"] for r in plan]
    actual=[r["actor"] for r in summary]
    if len(set(expected))!=len(expected) or actual!=expected[:len(actual)]:
        raise ValueError("Capture receipts do not follow the sealed candidate order")
    return zip(plan,summary)


def measured_state(step):
    return arm_vector([*step["measured_arm"],step["measured_gripper"]])


def checked_preparation_labels(episode, physical, preceding):
    """Verify actions and observations of just the admitted preparation ticks."""
    count=len(physical)
    if not count or len(episode["action"])<=count:
        raise ValueError("Need a measured preparation and an independent expert tail")
    states=np.stack([measured_state(step) for step in [preceding,*physical[:-1]]])
    commands=np.array([[*step["command_arm"],step["command_gripper"]] for step in physical],dtype=float)
    if (not all(step["phase"]==0 and step["completed_guard_step"] and not step["contacts"]
                and not step["event"]["held"] and not step["event"]["target_neighbor_contact"] for step in physical)
            or not np.all(episode["phase"][:count]==0)
            or not np.array_equal(episode["stamp_s"][:count],np.arange(count)/20)
            or not np.allclose(episode["action"][:count],commands,rtol=0,atol=1e-7)
            or not np.allclose(episode["state"][:count],states,rtol=0,atol=1e-5)
            or not np.allclose(episode["state"][count],measured_state(physical[-1]),rtol=0,atol=1e-5)):
        raise ValueError("Supervised preparation differs from the physically replayed actions and states")
    return dict(ticks=count,max_command_error=float(np.abs(episode["action"][:count]-commands).max()),
                max_joint_error_rad=float(np.abs(episode["state"][:count,:7]-states[:,:7]).max()))


def checked_successor(later, preceding, stored, original_stock, pending):
    """Bind the first supervised input to the previous live exit before new actions."""
    if set(later["stock"])!=set(pending) or not set(pending)<=original_stock.keys():
        raise ValueError("Successor did not retain the expected unpicked stock")
    prior=measured_state(preceding)
    live=arm_vector(later["arm"])
    stored=arm_vector(stored)
    if not (np.allclose(live,prior,rtol=0,atol=1e-6) and np.allclose(live,stored,rtol=0,atol=1e-5)):
        raise ValueError("Successor label is not the same physical state as the prior exit")
    stock={actor:pose_gap(original_stock[actor],later["stock"][actor]) for actor in pending}
    if any(v["translation_mm"]>2. or v["rotation_deg"]>2. for v in stock.values()):
        raise ValueError("An unpicked instance moved beyond its original scene limit")
    return dict(prior_exit_to_entry=carried_state(live,prior),entry_to_label=carried_state(live,stored),
                stock_since_first_entry=stock)


def checked_lane(directory, lane, candidate, evidence):
    if load(directory/"acceptance.json")!=evidence:
        raise ValueError("Individual acceptance differs from the saved summary")
    if not evidence["accepted"]:
        return dict(stage=evidence["rejected_at"],rejection=evidence["rejection"])
    record=load(directory/"lane.json")
    guards=verify_pass(directory,lane,record,LIMITS)
    replay=evidence["replay"]
    handoff=replay["verified_recovery_handoff"]
    if replay["verified_recovery_transition_steps"]!=prefix_steps(candidate):
        raise ValueError("Independent replay did not reproduce the fixed history")
    first=evidence["replayed_first_handoff"]
    records=accepted_records(lane,record,evidence["replayed_rows"],directory,evidence["replayed_third_opening"],
                             aligned_first=first,pose=True)
    if (records!=evidence["recordings"] or first["prefix_frames"]!=handoff["brake_ticks"]+handoff["settle_ticks"]):
        raise ValueError("Training rows do not reproduce the checked handoff and successor records")
    raw=directory/"episodes"/record["rows"][0]["recording"]["file"]
    check_handoff_record(Path(records[0]["file"]),raw,first["prefix_frames"])
    exits,successors=[],[]
    supervised_preparation={}
    original_stock=record["rows"][0]["initial_fingerprint"]["stock"]
    if set(original_stock)!={job["actor"] for job in lane}:
        raise ValueError("Initial stock has a missing or unexpected instance")
    previous=None
    for i,(row,verified) in enumerate(zip(record["rows"],records,strict=True)):
        trace=load(directory/row["trace"])
        if trace.get("between_pick_transition"):
            raise ValueError("Unexpected motion between the consecutive picks")
        steps=trace["steps"]
        preparation=trace["preparation"]
        with np.load(verified["file"],allow_pickle=False) as episode:
            if i:
                carried=checked_successor(row["initial_fingerprint"],previous,episode["state"][0],
                                          original_stock,[job["actor"] for job in lane[i:]])
                successors.append(dict(row=row["row"],**carried))
            if not i:
                n=prefix_steps(candidate)
                if (preparation[:n]!=candidate["expected_frames"]
                        or len(preparation)!=n+first["prefix_frames"]):
                    raise ValueError("The archived failed policy prefix was not kept separate from the expert handoff")
                supervised_preparation["first_handoff"]=checked_preparation_labels(episode,preparation[n:],preparation[n-1])
            elif i==2:
                from align_depth_grasp_opening import OPENING_STEPS
                if len(preparation)!=OPENING_STEPS:
                    raise ValueError("Missing third-row opening before the recorded replay")
                supervised_preparation["third_opening"]=checked_preparation_labels(episode,preparation,previous)
            elif preparation:
                raise ValueError("Unexpected preparation injected before the second row")
        exits.append(dict(row=row["row"],frames=verified["frames"],episode=verified["job"]["id"],
                          minimum_final_clearance_m=min(x["event"]["clearance_m"] for x in steps[-6:])))
        previous=steps[-1]
    return dict(stage="verified",prefix_steps=prefix_steps(candidate),handoff=handoff,guards=guards,rows=exits,
                successors=successors,supervised_preparation=supervised_preparation)


def audit(capture, rebuilt):
    proto=load(capture/"protocol.json")
    ref=rebuilt/"collection/protocol.json"
    proof=load(ref)
    manifest_path=rebuilt/"training_manifest.json"
    manifest=load(manifest_path)
    approved={r["job"]["actor"] for r in manifest["examples"] if r["job"]["row"]==1}
    lanes={lane[0]["actor"]:lane for lane in proof["lanes"]}
    if (proto["protocol"]!=POSE_COLLECTION or not proto["not_promoted"] or not proto["independent_replay_required"]
            or not proto["source"]["terminal_source"] or proto["rows"]!=proto["source"]["rows"]
            or proto["manifest_sha256"]!=digest(manifest_path) or manifest["capture_protocol_sha256"]!=digest(ref)
            or {r["actor"] for r in proto["rows"]}!=approved or not approved<=lanes.keys()):
        raise ValueError("Not the fixed original training-only pose recovery")
    held_out={tuple(x) for x in proof["excluded_validation_columns"]}
    if any((lanes[a][0]["level"],lanes[a][0]["column"]) in held_out for a in approved):
        raise ValueError("A recovery candidate overlaps an isolated validation column")
    planned=[r for r in proto["rows"] if r["status"]=="requires_physical_recheck"]
    seal_path=capture/"finished.json"
    seal=load(seal_path) if seal_path.is_file() else None
    summary_path=capture/"summary.json"
    saved=load(summary_path) if summary_path.is_file() else []
    cases=[]
    for candidate,evidence in completed_prefix(planned,saved):
        lane=lanes[candidate["actor"]]
        k=lane[0]
        folder=capture/f"level_{k['level']}_column_{k['column']:02d}"
        cases.append(dict(sku=k["sku"],actor=k["actor"],**checked_lane(folder,lane,candidate,evidence)))
    counts=Counter(r["stage"] for r in cases)
    ids=[r["episode"] for c in cases if c["stage"]=="verified" for r in c["rows"]]
    if len(ids)!=len(set(ids)):
        raise ValueError("Accepted sample identity overlaps another candidate")
    if seal is not None:
        view=capture/"verified_corrective_examples.json"
        v=load(view)
        admitted=[row for e in saved if e["accepted"] for row in e["recordings"]]
        if (seal["attempted"]!=len(planned) or seal["verified"]!=counts["verified"] or len(saved)!=len(planned)
                or seal["training_view_sha256"]!=digest(view) or seal["promoted"] or v["examples"]!=admitted
                or v["summary_sha256"]!=digest(summary_path) or v["source_protocol_sha256"]!=digest(capture/"protocol.json")):
            raise ValueError("Sealed training view differs from the independently checked receipts")
    return dict(planned=len(planned),attempted=len(saved),verified=counts["verified"],by_stage=dict(counts),
                examples=len(ids),sealed=seal is not None,cases=cases,new_commands_executed=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",type=Path,required=True)
    p.add_argument("--rebuilt",type=Path,required=True)
    print(json.dumps(audit(**vars(p.parse_args())),indent=2))
