"""Select bounded late recovery witnesses from guarded corrective-policy rollouts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from audit_depth_grasp_rollout_comparison import audit
from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_recovery_handoff import MAX_SETTLE_TICKS, brake_path
from depth_grasp_recovery_prefix import witness
from depth_grasp_target_anchor import digest, load


LATE_BOUNDARIES = tuple(range(66, 241, EXECUTION_CHUNK))
POSE_BOUNDARIES = tuple(range(2*EXECUTION_CHUNK, LATE_BOUNDARIES[-1]+1, EXECUTION_CHUNK))
CONTACT_BUFFER_STEPS = 12
TOTAL_PICK_STEPS = 600
MIN_TAIL_BUDGET = 320
PROTOCOL = "logged_late_precontact_recovery_witness_v1"
POSE_DIAGNOSTIC = "reference_pose_ranked_precontact_shortlist_v1"
POSE_WITNESS = "sealed_reference_pose_ranked_precontact_witness_v1"


def admissible_windows(trace, target_start, limits, *, boundaries=LATE_BOUNDARIES):
    """Search only within one continuous prefix, never after a broken guard."""
    frames = trace["steps"]
    stock = trace.get("stock_contacts") or {}
    recorded_contacts = [c["control_step"] for c in stock.get("last_substeps", [])
                         if any(hit["robot"] for hit in c["contacts"])]
    first_non_open = next((x["step"] for x in frames if not .5 <= x["command_gripper"] <= 1.), None)
    first_hold = next((x["step"] for x in frames if (x.get("event") or {}).get("held")), None)
    # A truncated contact history bounds the prefix, but never certifies its clearance.
    stops = [len(frames), *recorded_contacts]
    stops.extend(x for x in (first_non_open, first_hold) if x is not None)
    cutoff = min(stops) - CONTACT_BUFFER_STEPS
    status = "no_late_boundary_before_contact_or_stop"
    timing=dict(earliest_logged_contact_step=min(recorded_contacts,default=None),
                earliest_non_open_step=first_non_open,planned_stop_before=cutoff+CONTACT_BUFFER_STEPS)
    windows=[]
    for n in reversed(boundaries):
        if n > cutoff:
            continue
        rejection = witness(frames, target_start, n)
        if rejection:
            status = rejection
            continue
        previous, last = (np.asarray(x["command_arm"], dtype=float) for x in frames[n-2:n])
        try:
            path = brake_path(previous, last, limits)
        except ValueError:
            status = "no_legal_brake"
            continue
        allowance = TOTAL_PICK_STEPS - n - len(path) - MAX_SETTLE_TICKS
        if allowance < MIN_TAIL_BUDGET:
            status = "insufficient_expert_tail_budget"
            continue
        windows.append(dict(status="requires_physical_recheck",prefix_steps=n,
            checked_handoff=dict(brake_steps=len(path),maximum_brake_joint_travel_rad=float(
                np.max(np.abs(path-last))),remaining_ticks_after_maximum_settle=allowance),**timing))
    return windows,dict(status=status,**timing)


def late_candidate(trace, target_start, limits):
    choices,reason=admissible_windows(trace,target_start,limits)
    return choices[0] if choices else reason


def near_grasp_candidate(trace,target_start,limits,reference):
    from audit_depth_grasp_pose_coverage import relative_position,unit_quat
    from verify_depth_grasp_lane_evidence import rotation_deg
    choices,reason=admissible_windows(trace,target_start,limits,boundaries=POSE_BOUNDARIES)
    if not choices:
        return reason
    pos,rot=relative_position(reference),unit_quat(reference)

    def details(item):
        f=trace["steps"][item["prefix_steps"]-1]
        dist=float(1000.*np.linalg.norm(relative_position(f)-pos))
        angle=rotation_deg(unit_quat(f),rot)
        return dict(item,distance_mm=dist,angular_error_deg=angle,
                    rank_distance=max(dist/20.,angle/12.))

    values=list(map(details,choices))
    ranking=lambda r:(r["rank_distance"],-r["prefix_steps"])
    late=[r for r in values if r["prefix_steps"] in LATE_BOUNDARIES]
    closest=min(values,key=ranking)
    return dict(status="numerical_candidate_only",admissible_boundaries=len(choices),
                latest=details(choices[0]),nearest=closest,
                nearest_late=min(late,key=ranking) if late else None)


def read_limits(urdf, names):
    joints = {j.attrib["name"]: j.find("limit") for j in ET.parse(urdf).getroot().findall("joint")}
    values = [(float(joints[n].attrib["lower"]), float(joints[n].attrib["upper"])) for n in names]
    limits = np.asarray(values, dtype=float)
    if limits.shape != (7, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("Expected seven bounded arm joints")
    return limits


def review(comparison, rebuilt, urdf, *, require_terminal=True, fit=None, rank_near_grasp=False):
    bound = audit(comparison,fit=fit)
    policy = load(comparison/"protocol.json")
    root_fit=comparison.parent/"fit" if fit is None else fit
    fit = load(root_fit/"protocol.json")
    allowed={"full_combined_scene_corrective_relative_dit_v1"}
    if rank_near_grasp:
        allowed.add("full_combined_scene_corrective_velocity_dit_v1")
    source = rebuilt/"training_manifest.json"
    manifest = load(source)
    if (require_terminal and not bound["terminal"]
            or policy["protocol"] not in allowed
            or policy.get("joint_velocity_protocol")!=fit.get("joint_velocity_protocol")
            or policy["learned_policy_uses_simulator_planning_geometry"]
            or not policy.get("corrective_training_view_sha256")
            or policy["corrective_training_view_sha256"] != fit["corrective_training_view_sha256"]
            or fit["rebuilt_manifest_sha256"] != digest(source)
            or policy["rebuilt_provenance_sha256"] != manifest["capture_protocol_sha256"]
            or manifest["capture_protocol_sha256"] != digest(rebuilt/"collection/protocol.json")):
        raise ValueError("Expected a checksum-bound corrective policy with the original fixed-scene data")
    roster = load(comparison/"summary.json")[:bound["counts"].get("completed", 0)]
    approved = {(r["job"]["level"], r["job"]["column"]): r for r in manifest["examples"]
                if r["job"]["row"] == 1}
    if not approved or any(list(k) in policy["held_out_columns"] for k in approved):
        raise ValueError("Recovery cannot select original held-out columns")
    results = []
    for lane, item in zip(policy["lanes"], roster):
        j = lane[0]
        key = j["level"], j["column"]
        if key not in approved:
            continue
        rec = approved[key]
        result = dict(level=key[0], column=key[1], sku=j["sku"], actor=j["actor"])
        results.append(result)
        if not item["geometry_full_pass"]:
            result["status"] = "no_certified_geometry_reference"
            continue
        name = f"level_{key[0]}_column_{key[1]:02d}.json"
        g, l = (load(comparison/sub/name) for sub in ("geometry", "learned"))
        if g["reset_after_start"] or l["reset_after_start"]:
            raise ValueError("Recovery source unexpectedly reset")
        if not l["rows"] or l["rows"][0]["held_clear"]:
            result["status"] = "not_a_failed_first_approach"
            continue
        a, b = g["rows"][0], l["rows"][0]
        start = b["initial_fingerprint"]
        if start is None or start != a["initial_fingerprint"] or b["actor"] != rec["job"]["actor"]:
            result["status"] = "non_matching_start"
            continue
        if Path(b["trace"]).name != b["trace"]:
            raise ValueError("Invalid learned trace path")
        leaf = comparison/"learned"/b["trace"]
        trace = load(leaf)
        if trace["preparation"] or trace.get("between_pick_transition"):
            raise ValueError("Late recovery must come from the unchanged first-pick stream")
        verified = Path(rec["file"]).resolve(strict=True)
        if not verified.is_relative_to((rebuilt/"collection").resolve()) or digest(verified) != rec["sha256"]:
            raise ValueError("Original training evidence changed")
        limits = read_limits(urdf, rec["joint_names"])
        if rank_near_grasp:
            from audit_depth_grasp_pose_coverage import first_confirmed_hold
            geom=load(comparison/"geometry"/a["trace"])
            reference=first_confirmed_hold(geom["steps"])
            if reference is None or geom["preparation"] or geom.get("between_pick_transition"):
                raise ValueError("The diagnostic requires a certified first-pick grasp reference")
            result.update(near_grasp_candidate(trace,start["stock"][b["actor"]][0],limits,reference))
            if result["status"]=="numerical_candidate_only":
                result.update(initial_fingerprint=start,source_sha256=rec["sha256"],
                              learned_trace=b["trace"],learned_trace_sha256=digest(leaf))
            continue
        result.update(late_candidate(trace, start["stock"][b["actor"]][0], limits))
        if result["status"] == "requires_physical_recheck":
            result.update(initial_fingerprint=start, source_sha256=rec["sha256"], learned_trace=b["trace"],
                          learned_trace_sha256=digest(leaf), expected_frames=trace["steps"][:result["prefix_steps"]],
                          selection_protocol=PROTOCOL, brake_handoff=True)
    if bound["terminal"] and len(results) != len(approved):
        raise ValueError("Terminal comparison did not cover each original training column")
    return dict(protocol=POSE_DIAGNOSTIC if rank_near_grasp else PROTOCOL,
                terminal_source=bound["terminal"],allowed_boundaries=POSE_BOUNDARIES if rank_near_grasp else LATE_BOUNDARIES,
                checkpoint_sha256=bound["checked_weight_sha256"], comparison_sha256=digest(comparison/"protocol.json"),
                manifest_sha256=digest(source), urdf_sha256=digest(urdf),
                physically_certified=0, results=results)


def seal_pose_candidates(comparison, rebuilt, urdf, fit):
    """Recompute from terminal same-weight evidence; never accept a diagnostic shortlist as input."""
    report=review(comparison,rebuilt,urdf,require_terminal=True,fit=fit,rank_near_grasp=True)
    results=[]
    for row in report.pop("results"):
        row=dict(row)
        if row["status"]=="numerical_candidate_only":
            entry=row["nearest"]
            path=comparison/"learned"/row["learned_trace"]
            if digest(path)!=row["learned_trace_sha256"]:
                raise ValueError("Archived contact/pose trace changed during sealing")
            steps=load(path)["steps"][:entry["prefix_steps"]]
            row.update(entry,selection_protocol=POSE_WITNESS,terminal_source=True,brake_handoff=True,
                       expected_frames=steps)
            from depth_grasp_recovery_prefix import prefix_steps
            prefix_steps(row)
        results.append(row)
    return dict(report,protocol=POSE_WITNESS,allowed_boundaries=list(POSE_BOUNDARIES),rows=results,source_comparison=str(comparison),
                source_fit=str(fit),source_urdf=str(urdf))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("comparison", "rebuilt", "urdf"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--snapshot", action="store_true", help="Read active results; not eligible for capture")
    p.add_argument("--fit",type=Path)
    p.add_argument("--rank-near-grasp",action="store_true",help="Read-only numerical shortlist, not a physical witness")
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()
    result = review(args.comparison,args.rebuilt,args.urdf,require_terminal=not args.snapshot,
                    fit=args.fit,rank_near_grasp=args.rank_near_grasp)
    if args.summary_only:
        rows = result.pop("results")
        result["counts"] = dict(Counter(r["status"] for r in rows))
        result["results"] = [{k:r[k] for k in r if k not in ("expected_frames","initial_fingerprint")} for r in rows]
    print(json.dumps(result, indent=2))
