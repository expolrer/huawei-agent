"""Bind a new expert continuation to a physically verified policy retirement."""

import argparse
from collections import Counter
import math
from pathlib import Path
import json

from audit_depth_grasp_rollout_comparison import audit
from depth_grasp_target_anchor import digest, load
from verify_depth_grasp_lane_evidence import inspect_held_prefix


PROTOCOL = "observed_first_retirement_context_v1"
POST_RETIREMENT_POLICY = "full_combined_scene_post_retirement_relative_dit_v1"
PURE = {"full_combined_scene_corrective_relative_dit_v1", "full_combined_scene_late_corrective_relative_dit_v1",
        "full_combined_scene_corrective_velocity_dit_v1", "full_combined_scene_target_relative_observation_dit_v1",
        "full_combined_scene_observed_relative_dit_v1"}


class ContextMismatch(ValueError):
    """A guarded physical replay diverged from the recorded context."""


class ContextNeighborContact(ValueError):
    """A physical exit touched a still-unpicked item and cannot seed training."""

    def __init__(self, step):
        self.step=step
        super().__init__(f"First-pick context contacted a neighbor at control step {step}")


def is_supported_policy(comparison, fit):
    name = comparison["protocol"]
    if name == POST_RETIREMENT_POLICY:
        source_view = comparison.get("next_row_training_view_sha256")
        return (isinstance(source_view, str) and len(source_view)==64
                and all(c in "0123456789abcdef" for c in source_view)
                and source_view==fit.get("next_row_training_view_sha256"))
    return name in PURE


def validate_context_commands(steps):
    if not 6 <= len(steps) <= 600:
        raise ValueError("Missing complete first-pick command history")
    held = 0
    expected_phase = 0
    for i, frame in enumerate(steps, 1):
        action = frame["command_arm"]
        event = frame["event"]
        if (frame["step"] != i or len(action) != 7 or not all(math.isfinite(q) for q in action)
                or not -1. <= frame["command_gripper"] <= 1. or frame["phase"] != expected_phase
                or not frame["completed_guard_step"] or frame["contacts"] or not event
                or (expected_phase == 2 and not event["held"])):
            raise ValueError("First-pick context contains invalid motion or contact evidence")
        if event["target_neighbor_contact"]:
            raise ContextNeighborContact(i)
        held = held + 1 if event["held"] else 0
        if held >= 6:
            expected_phase = 2
    if not all(f["event"]["held"] and math.isfinite(f["event"]["clearance_m"])
               and f["event"]["clearance_m"] >= .017 for f in steps[-6:]):
        raise ValueError("First-row context did not physically finish withdrawal")


def review(comparison, rebuilt, *, fit=None):
    bound = audit(comparison,fit=fit)
    p = load(comparison/"protocol.json")
    cohort = load(rebuilt/"training_manifest.json")
    manifest_hash = digest(rebuilt/"training_manifest.json")
    fit = comparison.parent/"fit" if fit is None else fit
    fit_protocol = load(fit/"protocol.json")
    if (not is_supported_policy(p,fit_protocol) or p["learned_policy_uses_simulator_planning_geometry"]
            or p.get("simulator_grasp_flag_used_only_for_paired_grip_latch")
            or p.get("arm_command_intervention") or p.get("requires_physical_return_to_arrival")
            or p["rebuilt_provenance_sha256"]!=cohort["capture_protocol_sha256"]
            or p["rebuilt_provenance_sha256"]!=digest(rebuilt/"collection/protocol.json")
            or fit_protocol["rebuilt_manifest_sha256"]!=manifest_hash):
        raise ValueError("Next-row recovery needs the checksum-bound pure fixed-scene rollout")
    fit_lanes = {}
    for record in cohort["examples"]:
        j=record["job"]
        if j["split"]!="train":
            raise ValueError("Prospective context contains a validation recording")
        fit_lanes.setdefault((j["level"],j["column"]),{})[j["row"]]=j["actor"]
    if set(fit_lanes)!=set(map(tuple,p["trained_columns"])) or set(fit_lanes)&set(map(tuple,p["held_out_columns"])):
        raise ValueError("Original fit and held-out columns are not disjoint")
    directory=comparison/"learned"
    results=[]
    for lane in p["lanes"][:bound["counts"].get("completed",0)]:
        first, second, third=lane
        key=first["level"],first["column"]
        if key not in fit_lanes:
            continue
        if fit_lanes[key]!={i["row"]:i["actor"] for i in lane}:
            raise ValueError("Fixed training column instance changed")
        leaf=directory/f"level_{key[0]}_column_{key[1]:02d}.json"
        trial=load(leaf)
        rows=trial["rows"]
        checked=inspect_held_prefix(directory,lane,trial,p)
        entry=dict(level=key[0],column=key[1],sku=first["sku"],actor=first["actor"],
                   physical_held_exits=checked["physical_held_exits"],strict_held_exits=checked["strict_held_exits"])
        results.append(entry)
        if checked["physical_held_exits"]!=1 or len(rows)!=2 or rows[1]["held_clear"] or not rows[1]["initial_fingerprint"]:
            entry["status"]="no_verified_retirement_followed_by_second_pick_failure"
            continue
        a,b=rows
        start=a["initial_fingerprint"]
        nxt=b["initial_fingerprint"]
        if (not start or set(start["stock"])!={j["actor"] for j in lane}
                or set(nxt["stock"])!={second["actor"],third["actor"]}
                or b["actor"]!=second["actor"] or b["row"]!=2 or not b["from_live_scene"]):
            raise ValueError("Second pick did not use the two remaining live instances")
        trace_file=directory/a["trace"]
        trace=load(trace_file)
        if trace["preparation"] or trace.get("between_pick_transition"):
            raise ValueError("Retirement context must be the original first-pick stream")
        try:
            validate_context_commands(trace["steps"])
        except ContextNeighborContact as exc:
            entry.update(status="rejected_first_withdrawal_touched_unpicked_stock",contact_step=exc.step,
                         first_trace_sha256=digest(trace_file),source_lane_sha256=digest(leaf),
                         first_pick_trainable=False,terminal_source=bound["terminal"])
            continue
        entry.update(status="requires_physical_recheck", first_trace_sha256=digest(trace_file),
                     source_lane_sha256=digest(leaf), expected_frames=trace["steps"],
                     initial_fingerprint=start, second_initial_fingerprint=nxt, second_actor=second["actor"],
                     second_failure=b.get("error") or b.get("end_reason"),
                     terminal_source=bound["terminal"], first_pick_trainable=False)
    return dict(protocol=PROTOCOL, terminal_source=bound["terminal"], checkpoint_sha256=bound["checked_weight_sha256"],
                reference_protocol_sha256=digest(comparison/"protocol.json"), training_manifest_sha256=manifest_hash,
                new_training_records=0, results=results)


def replay_first_context(cap, witness, live_fingerprint):
    """Replay context only; caller still has to verify the next pick in the same scene."""
    if (witness["status"]!="requires_physical_recheck" or witness["first_pick_trainable"]
            or not witness["terminal_source"] or live_fingerprint!=witness["initial_fingerprint"]
            or cap.events or cap.trace or cap.retain_frames):
        raise ValueError("No sealed untouched retirement context, or context recording enabled")
    history=witness["expected_frames"]
    validate_context_commands(history)
    cap.strict_preparation=False
    for frame in history:
        cap.phase=frame["phase"]
        cap.tick(frame["command_arm"],frame["command_gripper"])
        if cap.trace[-1]!=frame:
            raise ContextMismatch("Retirement context did not exactly reproduce its measured evidence")


def check_second_entry(witness, live_fingerprint, actor):
    if actor!=witness["second_actor"] or live_fingerprint!=witness["second_initial_fingerprint"]:
        raise ContextMismatch("Second pick no longer starts from the observed post-retirement state")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison",required=True,type=Path)
    parser.add_argument("--rebuilt",required=True,type=Path)
    parser.add_argument("--fit",type=Path)
    args=parser.parse_args()
    result=review(**vars(args))
    fields=("expected_frames","initial_fingerprint","second_initial_fingerprint")
    result["counts"]=dict(Counter(x["status"] for x in result["results"]))
    result["results"]=[{k:v for k,v in row.items() if k not in fields} for row in result["results"]]
    print(json.dumps(result,indent=2))
