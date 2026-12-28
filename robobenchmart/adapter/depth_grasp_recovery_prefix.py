"""Find real policy deviations worth replaying, without certifying them from logs."""

import argparse
import json
from pathlib import Path

import numpy as np

from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_return_pairing import PURE_PROTOCOLS
from depth_grasp_target_anchor import digest, load


PREFIX_STEPS = 2 * EXECUTION_CHUNK
BOUNDARIES = tuple(range(PREFIX_STEPS, 61, EXECUTION_CHUNK))
MIN_MEASURED_MAE_RAD = .035
MAX_TARGET_TRANSLATION_M = .001
LATE_COLLECTION = "late_precontact_collection_v1"
LATE_HANDOFF_COLLECTION = "late_precontact_handoff_collection_v2"
POSE_COLLECTION = "pose_ranked_precontact_handoff_collection_v1"
PATH_DEPARTURE_WITNESS = "sealed_path_departure_precontact_witness_v1"
TOOL_FALLBACK_WITNESS = "sealed_joint_path_or_tool_departure_precontact_witness_v2"
TOOL_DEPARTURE_BAND_MM = 20.
PATH_DEPARTURE_SIDES = ("before", "after_confirmation")
LATE_EPISODE_OFFSET = 30000
EARLY_EPISODE_OFFSET = 20000
POSE_EPISODE_OFFSET = 50000


def prefix_steps(candidate):
    n=candidate.get("prefix_steps",PREFIX_STEPS)
    boundaries=BOUNDARIES
    if "selection_protocol" in candidate:
        from audit_depth_grasp_late_recovery import CONTACT_BUFFER_STEPS, LATE_BOUNDARIES, PROTOCOL, POSE_BOUNDARIES, POSE_WITNESS
        mode=candidate["selection_protocol"]
        if mode not in (PROTOCOL,POSE_WITNESS,PATH_DEPARTURE_WITNESS,TOOL_FALLBACK_WITNESS) or candidate.get("brake_handoff") is not True:
            raise ValueError("Late recovery requires its explicit bounded handoff")
        if mode!=PROTOCOL and candidate.get("terminal_source") is not True:
            raise ValueError("Pose recovery must be sealed before running physics")
        boundaries=POSE_BOUNDARIES if mode!=PROTOCOL else LATE_BOUNDARIES
        if (type(n) is not int or type(candidate.get("planned_stop_before")) is not int
                or n+CONTACT_BUFFER_STEPS>candidate["planned_stop_before"]):
            raise ValueError("Late recovery did not preserve the precontact buffer")
        if mode in (PATH_DEPARTURE_WITNESS,TOOL_FALLBACK_WITNESS):
            side=candidate.get("departure_side")
            d=candidate["path_departure"]
            start,end=d["start_step"],d["confirmed_step"]
            if (side not in PATH_DEPARTURE_SIDES or type(start) is not int or type(end) is not int or start<1
                    or end-start!=EXECUTION_CHUNK-1 or (n>=start if side=="before" else n<end)):
                raise ValueError("The replay boundary no longer matches its sealed departure side")
            if mode==TOOL_FALLBACK_WITNESS:
                metric=d.get("metric")
                if metric not in ("joint_path_rms", "relative_tool_path"):
                    raise ValueError("The fallback witness lacks its measured coordinate system")
                if metric=="relative_tool_path" and (d["diagnostic_band_mm"]!=TOOL_DEPARTURE_BAND_MM
                        or not np.isfinite(d["path_error_mm"]) or d["path_error_mm"]<=TOOL_DEPARTURE_BAND_MM):
                    raise ValueError("Invalid relative tool departure evidence")
    if type(n) is not int or n not in boundaries or len(candidate["expected_frames"])!=n:
        raise ValueError("Recovery witness is not one of the declared replan boundaries")
    return n


def witness(frames, target_start, n=PREFIX_STEPS):
    if len(frames) < n:
        return "short_prefix"
    for i, frame in enumerate(frames[:n], 1):
        ev = frame.get("event")
        if (frame["step"] != i or frame["phase"] != 0 or not frame["completed_guard_step"]
                or frame["contacts"] or not ev or ev["held"] or ev["target_neighbor_contact"]):
            return "non_precontact_or_rejected"
        q = np.asarray(frame["command_arm"], dtype=float)
        measured = np.asarray(frame["measured_arm"], dtype=float)
        target = np.asarray(frame["target_xyz"], dtype=float)
        gripper = frame["command_gripper"]
        if (q.shape != (7,) or measured.shape != (7,) or target.shape != (3,)
                or not np.isfinite(np.r_[q, measured, target, gripper]).all()):
            return "invalid_motion"
        if not .5 <= gripper <= 1.:
            return "gripper_already_commanded_to_close"
        if np.linalg.norm(target - target_start) > MAX_TARGET_TRANSLATION_M:
            return "target_already_displaced"
    return None


def earliest_deviation(ref,live,start,actions,states,adaptive):
    selected={}
    for n in BOUNDARIES if adaptive else (PREFIX_STEPS,):
        reason=witness(live,start,n) or witness(ref,start,n)
        if reason:
            return dict(selected,status=reason,rejected_at_boundary=n)
        issued=np.asarray([f["command_arm"]+[f["command_gripper"]] for f in ref[:n]],dtype=np.float32)
        measured=np.asarray([f["measured_arm"] for f in ref[:n]],dtype=np.float32)
        if not (np.array_equal(issued,actions[:n]) and np.array_equal(measured,states[1:n+1,:7])):
            return dict(selected,status="reference_not_exact_training_prefix",rejected_at_boundary=n)
        delta=np.asarray([f["measured_arm"] for f in live[:n]])-measured
        averaged=delta[-EXECUTION_CHUNK:] if adaptive else delta
        score=float(np.abs(averaged).mean())
        selected=dict(measured_prefix_mae_rad=float(np.abs(delta).mean()),
                      measured_trigger_window_mae_rad=score,max_last_step_delta_rad=float(np.abs(delta[-1]).max()),
                      checked_through_steps=n)
        if score>=MIN_MEASURED_MAE_RAD:
            return dict(selected,status="requires_physical_recheck",prefix_steps=n)
    return dict(selected,status="below_deviation_floor")


def review(run, rebuilt, adaptive=False):
    folder=run/"comparison"
    protocol=load(folder/"protocol.json")
    manifest=load(rebuilt/"training_manifest.json")
    capture=rebuilt/"collection/protocol.json"
    fit=load(run/"fit/finished.json")
    if (protocol["protocol"] not in PURE_PROTOCOLS or not protocol["all_fixed_stock_columns"]
            or protocol["checkpoint_sha256"]!=fit["candidate_sha256"]
            or protocol["checkpoint_sha256"]!=digest(run/"fit/latest.pt")
            or protocol["rebuilt_provenance_sha256"]!=digest(capture)
            or manifest["capture_protocol_sha256"]!=digest(capture)):
        raise ValueError("Unverified pure-policy or rebuilt-data lineage")
    approved={(r["job"]["level"],r["job"]["column"]):r for r in manifest["examples"] if r["job"]["row"]==1}
    seen=set()
    result=[]
    for item in load(folder/"summary.json"):
        key=item["level"],item["column"]
        if key not in approved:
            continue
        if key in seen or list(key) in protocol["held_out_columns"] or list(key) not in protocol["trained_columns"]:
            raise ValueError("Duplicate or leaked training column")
        seen.add(key)
        rec=approved[key]
        name=f"level_{key[0]}_column_{key[1]:02d}.json"
        base,learner=(folder/n for n in ("geometry","learned"))
        comparison=[load(p/name) for p in (base,learner)]
        row=dict(level=key[0],column=key[1],sku=item["sku"],actor=rec["job"]["actor"])
        result.append(row)
        if any(t["reset_after_start"] or not t["rows"] for t in comparison):
            row["status"]="setup_rejected"
            continue
        g,l=(t["rows"][0] for t in comparison)
        initial=l["initial_fingerprint"]
        if (not initial or initial!=g["initial_fingerprint"] or (g["row"],l["row"])!=(1,1)
                or g["actor"]!=l["actor"] or l["actor"]!=row["actor"]):
            row["status"]="non_matching_start"
            continue
        target_start=np.asarray(initial["stock"][row["actor"]][0], dtype=float)
        if target_start.shape!=(3,) or not np.isfinite(target_start).all():
            raise ValueError("Invalid target start pose")
        if any(Path(s["trace"]).name!=s["trace"] for s in (g,l)):
            raise ValueError("Trace escaped its scenario directory")
        gtrace,ltrace=(p/s["trace"] for p,s in ((base,g),(learner,l)))
        logs=[load(p) for p in (gtrace,ltrace)]
        if any(x["preparation"] or x.get("between_pick_transition") for x in logs):
            raise ValueError("First-row recovery prefix is not in the original control stream")
        ref,live=(x["steps"] for x in logs)
        source=Path(rec["file"])
        if not source.resolve(strict=True).is_relative_to((rebuilt/"collection").resolve()) or digest(source)!=rec["sha256"]:
            raise ValueError("Unverified training example")
        with np.load(source,allow_pickle=False) as data:
            row.update(earliest_deviation(ref,live,target_start,data["action"],data["state"],adaptive))
        if row["status"]!="requires_physical_recheck":
            continue
        row.update(status="requires_physical_recheck",initial_fingerprint=initial,source_sha256=rec["sha256"],
                   learned_trace=ltrace.name,learned_trace_sha256=digest(ltrace),
                   expected_frames=live[:row["prefix_steps"]])
    return dict(protocol="logged_precontact_recovery_candidates_v2" if adaptive else "logged_precontact_recovery_candidates_v1",
                steps=None if adaptive else PREFIX_STEPS,approved_boundaries=BOUNDARIES if adaptive else (PREFIX_STEPS,),
                comparison_sha256=digest(folder/"protocol.json"),checkpoint_sha256=fit["candidate_sha256"],
                manifest_sha256=digest(rebuilt/"training_manifest.json"),physically_certified=0,rows=result)


def replay_prefix(cap, candidate, live_fingerprint):
    """Reissue the exact old commands before planning a NEW supervised suffix.

    Caller must provide a sequence-guarded TracedCapture, active in the
    unmodified same world. Nothing here resets, teleports or chooses new labels.
    """
    if (candidate["status"]!="requires_physical_recheck" or live_fingerprint!=candidate["initial_fingerprint"]
            or cap.events or cap.trace):
        raise ValueError("Recovery replay does not match the untouched recorded start")
    expected=candidate["expected_frames"]
    start=np.asarray(live_fingerprint["stock"][candidate["actor"]][0],dtype=float)
    if witness(expected,start,prefix_steps(candidate)):
        raise ValueError("Invalid recovery witness")
    cap.phase=0
    cap.strict_preparation=True
    for before in expected:
        cap.tick(before["command_arm"],before["command_gripper"])
        if cap.trace[-1]!=before:
            raise ValueError("Recovery state did not reproduce the archived command and measured trace")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--rebuilt",required=True,type=Path)
    parser.add_argument("--adaptive",action="store_true")
    print(json.dumps(review(**vars(parser.parse_args())),indent=2))
