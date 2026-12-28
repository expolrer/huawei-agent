"""Bind a second training view to physical recovery and independent replay evidence."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from align_depth_grasp_opening import OPENING_STEPS
from depth_grasp_recovery_handoff import matches_feedback
from depth_grasp_recovery_prefix import (BOUNDARIES, EARLY_EPISODE_OFFSET, LATE_COLLECTION, LATE_EPISODE_OFFSET,
                                         LATE_HANDOFF_COLLECTION, POSE_COLLECTION, POSE_EPISODE_OFFSET,
                                         PREFIX_STEPS, prefix_steps)
from depth_grasp_target_anchor import digest, load


def verify_brake_prefix(joined, prefix, preparation, policy):
    """Reject supervised frames derived from anything but the replayed handoff."""
    n=len(policy)
    if (n<2 or len(preparation)!=n+prefix or preparation[:n]!=policy
            or not np.array_equal(joined["stamp_s"][:prefix],np.arange(prefix,dtype=np.float64)/20)):
        raise ValueError("Invalid timed preparation or a different policy prefix")
    hold=policy[-1]["command_gripper"]
    if not .5<=hold<=1.:
        raise ValueError("The replay prefix does not end with the verified open command")
    for i, step in enumerate(preparation[n:]):
        event=step["event"]
        command=np.asarray([*step["command_arm"],step["command_gripper"]])
        if (step["step"]!=n+i+1 or step["phase"]!=0 or not step["completed_guard_step"]
                or step["contacts"] or not event or event["held"] or event["target_neighbor_contact"]
                or step["command_gripper"]!=hold or command.shape!=(8,)
                or not np.allclose(joined["action"][i],command,atol=1e-7,rtol=0.)):
            raise ValueError("Braking command is not the exact guarded open-claw replay")
        if not matches_feedback(joined["state"][i],preparation[n+i-1]):
            raise ValueError("Braking input is not the preceding measured arm/gripper feedback")
    if not matches_feedback(joined["state"][prefix],preparation[-1]):
        raise ValueError("Expert continuation is not aligned to the final arm/gripper feedback")


def check_handoff_record(path, original, prefix, *, preparation=None, policy=None):
    if type(prefix) is not int or prefix<1 or (preparation is None)!=(policy is None):
        raise ValueError("Invalid handoff length or missing replay evidence")
    with np.load(path,allow_pickle=False) as joined, np.load(original,allow_pickle=False) as suffix:
        if set(joined.files)!=set(suffix.files) or not np.all(joined["phase"][:prefix]==0):
            raise ValueError("Invalid joined handoff episode schema or preparation phase")
        for name in suffix.files:
            expected=suffix[name]+prefix/20 if name=="stamp_s" else suffix[name]
            if not np.array_equal(joined[name][prefix:],expected):
                raise ValueError(f"Joined episode rewrote the independently replayed expert {name} tail")
        if preparation is not None:
            verify_brake_prefix(joined,prefix,preparation,policy)


def recompute_pose_source(source, rebuilt):
    from audit_depth_grasp_late_recovery import POSE_WITNESS, seal_pose_candidates
    from depth_grasp_recovery_prefix import PATH_DEPARTURE_WITNESS, TOOL_FALLBACK_WITNESS
    args=(Path(source["source_comparison"]),rebuilt,Path(source["source_urdf"]),Path(source["source_fit"]))
    if source["protocol"]==POSE_WITNESS:
        return seal_pose_candidates(*args)
    if source["protocol"] in (PATH_DEPARTURE_WITNESS,TOOL_FALLBACK_WITNESS):
        from audit_depth_grasp_current_recovery import seal_departure_candidates
        if source["protocol"]==TOOL_FALLBACK_WITNESS:
            return seal_departure_candidates(*args,source["departure_side"],tool_fallback=True)
        return seal_departure_candidates(*args,source["departure_side"])
    raise ValueError("Unknown sealed pose-recovery selection protocol")


def read_corrective(rebuilt, base, validation, root, *, late=False, pose=False):
    if late and pose:
        raise ValueError("Pose-ranked corrective data must be checked separately")
    protocol=root/"protocol.json"
    manifest=root/"verified_corrective_examples.json"
    summary=root/"summary.json"
    p,m,s,f=(load(path) for path in (protocol,manifest,summary,root/"finished.json"))
    modes={"corrective_precontact_collection_v1","corrective_precontact_collection_v2",
           "corrective_precontact_collection_v3"}
    if late:
        modes={LATE_COLLECTION,LATE_HANDOFF_COLLECTION}
    if pose:
        modes={POSE_COLLECTION}
    recorded_handoff=p["protocol"] in (LATE_HANDOFF_COLLECTION,POSE_COLLECTION)
    if (p["protocol"] not in modes
            or p["manifest_sha256"]!=digest(rebuilt/"training_manifest.json")
            or m["protocol"]!="verified_corrective_sequences_v2" or not m["independently_replayed"]
            or not m["not_merged_into_baseline"] or m["promoted"] or f["promoted"]
            or m["source_protocol_sha256"]!=digest(protocol) or m["summary_sha256"]!=digest(summary)
            or f["training_view_sha256"]!=digest(manifest)):
        raise ValueError("Corrective training view does not match its sealed collection and replay")
    planned_rows=[x for x in p["rows"] if x["status"]=="requires_physical_recheck"]
    planned=[x["actor"] for x in planned_rows]
    steps={x["actor"]:PREFIX_STEPS for x in planned_rows}
    planned_by_actor={x["actor"]:x for x in planned_rows}
    if pose:
        source=p["source"]
        if (not p.get("independent_replay_required") or not p.get("not_promoted")
                or p["rows"]!=source["rows"] or source!=recompute_pose_source(source,rebuilt)):
            raise ValueError("Pose-ranked view does not match the sealed evaluation and recomputed candidates")
        steps={x["actor"]:prefix_steps(x) for x in planned_rows}
    elif late:
        from audit_depth_grasp_late_recovery import LATE_BOUNDARIES, PROTOCOL
        if (not p.get("terminal_source") or p.get("allowed_boundaries")!=list(LATE_BOUNDARIES)
                or any(x.get("selection_protocol")!=PROTOCOL for x in planned_rows)):
            raise ValueError("Late corrective view requires a sealed late-v1 trajectory source")
        steps={x["actor"]:prefix_steps(x) for x in planned_rows}
    elif p["protocol"]!="corrective_precontact_collection_v1":
        if p.get("approved_boundaries")!=list(BOUNDARIES):
            raise ValueError("Adaptive recovery boundary list changed")
        steps={x["actor"]:prefix_steps(x) for x in planned_rows}
    accepted=[x for x in s if x["accepted"]]
    if ([x["actor"] for x in s]!=planned or len(set(planned))!=len(planned) or len(s)!=f["attempted"]
            or not accepted or len(accepted)!=f["verified"]
            or m["examples"]!=[r for x in accepted for r in x["recordings"]]):
        raise ValueError("No fully verified corrective sequences, or terminal coverage changed")
    forbidden={(r["job"]["level"],r["job"]["column"]) for r in validation}
    base_by_lane=defaultdict(dict)
    for r in base:
        j=r["job"]
        base_by_lane[j["level"],j["column"]][j["row"]]=j
    ids={r["job"]["id"] for r in base+validation}
    seen=set()
    files={Path(r["file"]).resolve() for r in base}
    for x in accepted:
        rows=x["recordings"]
        key=rows[0]["job"]["level"],rows[0]["job"]["column"]
        folder=root/f"level_{key[0]}_column_{key[1]:02d}"
        if (key in forbidden or key in seen or set(base_by_lane.get(key,{}))!={1,2,3}
                or len(rows)!=3 or len(x["replayed_rows"])!=3 or x["actor"]!=rows[0]["job"]["actor"]
                or x["replay"]["verified_recovery_transition_steps"]!=steps[x["actor"]]
                or load(folder/"acceptance.json")!=x):
            raise ValueError("Corrective sequence changed, is incomplete, or overlaps validation")
        if pose or late or p["protocol"]=="corrective_precontact_collection_v3":
            from depth_grasp_recovery_handoff import MAX_SETTLE_TICKS, SETTLE_SPEED_RAD_S, TRACKING_TOLERANCE_RAD
            h=x["replay"].get("verified_recovery_handoff")
            if (not h or not 1<=h["brake_ticks"]<=9 or not 3<=h["settle_ticks"]<=MAX_SETTLE_TICKS
                    or not 0.<=h["final_tracking_error_rad"]<=TRACKING_TOLERANCE_RAD
                    or not 0.<=h["final_measured_speed_rad_s"]<=SETTLE_SPEED_RAD_S):
                raise ValueError("Corrective labels require the physically verified bounded handoff")
        seen.add(key)
        for i,(r,replay) in enumerate(zip(rows,x["replayed_rows"],strict=True),1):
            source=base_by_lane[key][i]
            j=r["job"]
            ident=r["source_job_id"]
            offset=POSE_EPISODE_OFFSET if pose else LATE_EPISODE_OFFSET if late else EARLY_EPISODE_OFFSET
            if (source["id"]!=10000+ident or j!=dict(source,id=offset+ident) or j["id"] in ids
                    or replay["row"]!=i or replay["actor"]!=j["actor"]):
                raise ValueError("Corrective record does not identify the original trained column/row")
            ids.add(j["id"])
            expected=replay
            if i==1 and recorded_handoff:
                expected=x["replayed_first_handoff"]
                prefix=h["brake_ticks"]+h["settle_ticks"]
                captured=load(folder/"lane.json")["rows"][0]
                recorded=captured["recording"]
                episode_root=(folder/"episodes").resolve(strict=True)
                original=(episode_root/recorded["file"]).resolve(strict=True)
                if (not original.is_relative_to(episode_root) or digest(original)!=replay["sha256"]
                        or expected["base_sha256"]!=replay["sha256"] or expected["prefix_frames"]!=prefix
                        or expected["frames"]!=replay["frames"]+prefix or Path(r["file"]).name!=expected["file"]):
                    raise ValueError("First-row recovery requires exactly the guarded brake/settle duration")
            if i==3:
                expected=x["replayed_third_opening"]
                if (expected["base_sha256"]!=replay["sha256"]
                        or expected["frames"]!=replay["frames"]+OPENING_STEPS):
                    raise ValueError("Third-row opening was not recovered from the verified trajectory")
            path=Path(r["file"]).resolve(strict=True)
            if (path in files or not path.is_relative_to((folder/"episodes").resolve())
                    or (r["sha256"],r["frames"])!=(expected["sha256"],expected["frames"])
                    or digest(path)!=r["sha256"]):
                raise ValueError("Corrective recording changed, duplicated, or escaped its episode directory")
            if i==1 and recorded_handoff:
                trace=(folder/captured["trace"]).resolve(strict=True)
                if trace.parent!=folder.resolve():
                    raise ValueError("Braking trace escaped the verified lane")
                policy=planned_by_actor[x["actor"]]["expected_frames"]
                if len(policy)!=steps[x["actor"]]:
                    raise ValueError("The policy prefix no longer matches its replay length")
                check_handoff_record(path,original,prefix,preparation=load(trace)["preparation"],policy=policy)
            files.add(path)
    return m["examples"],digest(manifest)


def read_recovery_views(rebuilt, base, validation, early_root, late_root=None):
    early, early_sha=read_corrective(rebuilt,base,validation,early_root)
    if late_root is None:
        return early, early_sha, None
    late, late_sha=read_corrective(rebuilt,base,validation,late_root,late=True)
    examples=early+late
    if (len({r["job"]["id"] for r in examples})!=len(examples)
            or len({Path(r["file"]).resolve() for r in examples})!=len(examples)
            or early_sha==late_sha):
        raise ValueError("Early and late corrective views overlap")
    return examples, early_sha, late_sha


def read_pose_view(rebuilt, base, validation, root, existing):
    pose,sha=read_corrective(rebuilt,base,validation,root,pose=True)
    if ({r["job"]["id"] for r in pose}&{r["job"]["id"] for r in existing}
            or {Path(r["file"]).resolve() for r in pose}&{Path(r["file"]).resolve() for r in existing}):
        raise ValueError("Pose correction overlaps a previously admitted episode")
    return pose,sha


def read_supplemental_views(rebuilt, base, validation, recovery, *, next_root=None, pose_root=None):
    """Keep the entire prior train cohort before adding freshly replayed pose corrections."""
    existing=base+recovery+validation
    successor,pose=[],[]
    next_sha=pose_sha=None
    if next_root is not None:
        from capture_depth_grasp_next_rows import read_view
        successor,next_sha=read_view(rebuilt,next_root)
        if ({r["job"]["id"] for r in successor}&{r["job"]["id"] for r in existing}
                or {Path(r["file"]).resolve() for r in successor}&{Path(r["file"]).resolve() for r in existing}):
            raise ValueError("Post-retirement supervision reused an existing example")
    if pose_root is not None:
        pose,pose_sha=read_pose_view(rebuilt,base,validation,pose_root,existing+successor)
    return successor,next_sha,pose,pose_sha


def verify_combined_cohort(protocol, train, validation):
    if (protocol["training_episode_ids"]!=[r["job"]["id"] for r in train]
            or protocol["validation_episode_ids"]!=[r["job"]["id"] for r in validation]):
        raise ValueError("Checkpoint changed the ordered training or held-out cohort")
