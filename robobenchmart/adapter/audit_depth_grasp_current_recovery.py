"""Preview bounded re-collection at the current model's measured deviations, not old step numbers."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_depth_grasp_approach_timing import project_onto_path
from audit_depth_grasp_late_recovery import POSE_BOUNDARIES, admissible_windows, read_limits
from audit_depth_grasp_paired_path import precontact_prefix, precontact_progress
from audit_depth_grasp_pose_coverage import first_confirmed_hold, pose_coverage, relative_position, unit_quat
from audit_depth_grasp_rear_contact import contact_evidence
from audit_depth_grasp_rollout_comparison import audit
from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_recovery_prefix import (PATH_DEPARTURE_SIDES, PATH_DEPARTURE_WITNESS, TOOL_DEPARTURE_BAND_MM,
                                         TOOL_FALLBACK_WITNESS, prefix_steps, witness)
from depth_grasp_target_anchor import digest, load
from verify_depth_grasp_lane_evidence import rotation_deg


DIAGNOSTIC_JOINT_GAP_RAD=.05


def first_measured_deviation(geometry,policy):
    """Require a full consecutive block of measured divergence before closing or contact."""
    evidence=[]
    for tick,(a,b) in enumerate(zip(geometry,policy),1):
        if any(f["step"]!=tick for f in (a,b)):
            raise ValueError("Nonconsecutive measured control trace")
        if any(f["phase"]!=0 or not f["completed_guard_step"] or f["contacts"] or not f["event"] or
               f["event"]["held"] or f["event"]["target_neighbor_contact"] for f in (a,b)):
            break
        qa,qb=(np.asarray(f["measured_arm"],dtype=float) for f in (a,b))
        if any(x.shape!=(7,) or not np.isfinite(x).all() for x in (qa,qb)):
            raise ValueError("Missing seven measured joint angles")
        gap=float(np.abs(qb-qa).max())
        evidence.append(gap)
        if len(evidence)>=EXECUTION_CHUNK and min(evidence[-EXECUTION_CHUNK:])>DIAGNOSTIC_JOINT_GAP_RAD:
            return dict(start_step=tick-EXECUTION_CHUNK+1,confirmed_step=tick,minimum_joint_gap_rad=
                        min(evidence[-EXECUTION_CHUNK:]),maximum_joint_gap_rad=max(evidence[-EXECUTION_CHUNK:]))
    return None


def approach_progress(start_arm, geometry, policy):
    reference=[start_arm]+precontact_prefix(geometry)
    live=[start_arm]+precontact_prefix(policy)
    if min(len(reference),len(live))<2:
        return None
    if np.linalg.norm(np.diff(reference,axis=0),axis=1).sum()<=1e-5:
        return None
    return precontact_progress(reference,live,horizon=1)


def tool_path_departure(geometry, policy):
    reference,actual=(precontact_prefix(steps,measure=relative_position) for steps in (geometry,policy))
    if len(reference)<2 or len(actual)<EXECUTION_CHUNK:
        return None
    progress,rms,arc=project_onto_path(reference,actual,dimensions=3)
    if arc[-1]<=1e-6:
        return None
    errors=1000*np.sqrt(3.)*rms
    for i in range(len(errors)-EXECUTION_CHUNK+1):
        if np.all(errors[i:i+EXECUTION_CHUNK]>TOOL_DEPARTURE_BAND_MM):
            return dict(start_step=i+1,confirmed_step=i+EXECUTION_CHUNK,metric="relative_tool_path",
                        projected_progress=float(progress[i]/arc[-1]),path_error_mm=float(errors[i]),
                        diagnostic_band_mm=TOOL_DEPARTURE_BAND_MM)
    return None


def select_departure(joint, geometry, policy, *, tool_fallback=False):
    if not tool_fallback:
        return joint
    return dict(joint,metric="joint_path_rms") if joint is not None else tool_path_departure(geometry,policy)


def approach_evidence(start, geometry, policy, target, rear):
    g,h=geometry["steps"],policy["steps"]
    grasp=(pose_coverage(g,h,start["slot"]) if first_confirmed_hold(g) is not None else
           dict(diagnostic_status="no_consecutive_reference_hold"))
    return dict(path=approach_progress(start["arm"][:7],g,h),
                grasp_pose=grasp,rear_contact=contact_evidence(policy,target,rear))


def departure_brackets(departure, windows):
    """Bracket the sustained departure with independently admissible live-state boundaries."""
    tick=lambda w: w["prefix_steps"]
    before=max((w for w in windows if tick(w)<departure["start_step"]),key=tick,default=None)
    after=min((w for w in windows if tick(w)>=departure["confirmed_step"]),key=tick,default=None)
    return dict(before=before,after_confirmation=after,numerical_preview_only=True)


def verify_source_view(view_dir, rebuilt, protocol, fitted, fit):
    pose_key="pose_corrective_view_sha256"
    next_key="next_row_training_view_sha256"
    pose_view,next_view=(protocol.get(k) for k in (pose_key,next_key))
    if (pose_view,next_view)!=tuple(fitted.get(k) for k in (pose_key,next_key)):
        raise ValueError("Evaluation and fit use different corrective views")
    if pose_view and not next_view:
        root=view_dir if view_dir is not None else fit.parent/"capture"
        if (digest(root/"verified_corrective_examples.json")!=pose_view
                or load(root/"finished.json")["training_view_sha256"]!=pose_view):
            raise ValueError("Expected the exact verified pose-corrective view")
    elif (next_view and not pose_view
          and protocol["protocol"]=="full_combined_scene_post_retirement_relative_dit_v1"):
        from capture_depth_grasp_next_rows import read_view
        root=view_dir if view_dir is not None else fit.parent/"training_view"
        records,verified=read_view(rebuilt,root)
        ids=[r["job"]["id"] for r in records]
        train,val=(fitted[k] for k in ("training_episode_ids","validation_episode_ids"))
        if (verified!=next_view or not ids or len(set(train))!=len(train)
                or train[-len(ids):]!=ids or set(train)&set(val)):
            raise ValueError("Post-retirement replay view does not match the fitted training suffix")
    else:
        raise ValueError("Unsupported corrective source for path-departure replay")


def _review(capture,rebuilt,comparison,urdf,fit,side=None,*,tool_fallback=False):
    proof=audit(comparison,fit=fit)
    if side is not None and (side not in PATH_DEPARTURE_SIDES or not proof["terminal"]):
        raise ValueError("Path-departure collection requires a terminal, audited source and one fixed side")
    protocol=load(comparison/"protocol.json")
    fitted=load(fit/"protocol.json")
    manifest=load(rebuilt/"training_manifest.json")
    if (protocol["learned_policy_uses_simulator_planning_geometry"]
            or fitted["rebuilt_manifest_sha256"]!=digest(rebuilt/"training_manifest.json")
            or protocol["rebuilt_provenance_sha256"]!=manifest["capture_protocol_sha256"]
            or manifest["capture_protocol_sha256"]!=digest(rebuilt/"collection/protocol.json")):
        raise ValueError("Expected pure corrective weights and the original fixed-scene source")
    verify_source_view(capture,rebuilt,protocol,fitted,fit)
    approved={r["job"]["actor"]:r for r in manifest["examples"] if r["job"]["row"]==1}
    held={tuple(x) for x in protocol["held_out_columns"]}
    trained={tuple(x) for x in protocol["trained_columns"]}
    outcomes=[]
    selected=[]
    complete=proof["counts"].get("completed",0)
    for lane,pair in zip(protocol["lanes"][:complete],proof["guarded_comparisons"],strict=True):
        job=lane[0]
        ref=approved.get(job["actor"])
        if ref is None:
            continue
        key=(job["level"],job["column"])
        original=Path(ref["file"]).resolve(strict=True)
        if (key in held or key not in trained or not original.is_relative_to((rebuilt/"collection").resolve())
                or digest(original)!=ref["sha256"]):
            raise ValueError("A candidate references held-out or changed training data")
        status=dict(sku=job["sku"],actor=job["actor"],status="no_strict_geometry_reference")
        outcomes.append(status)
        if not pair["geometry_pass"]:
            continue
        filename=f"level_{job['level']}_column_{job['column']:02d}.json"
        folders=[comparison/x for x in ("geometry","learned")]
        g,h=(load(d/filename) for d in folders)
        status["status"]="not_a_failed_paired_first_approach"
        if g["reset_after_start"] or h["reset_after_start"] or not h["rows"] or h["rows"][0]["held_clear"]:
            continue
        a,b=g["rows"][0],h["rows"][0]
        start=b["initial_fingerprint"]
        if not start or start!=a["initial_fingerprint"] or a["actor"]!=b["actor"] or a["actor"]!=job["actor"]:
            continue
        for row in (a,b):
            if Path(row["trace"]).name!=row["trace"] or row["row"]!=1:
                raise ValueError("Unexpected trace path or row")
        raw=[(d/x["trace"]).read_bytes() for d,x in zip(folders,(a,b),strict=True)]
        trace=list(map(json.loads,raw))
        if any(x["preparation"] or x.get("between_pick_transition") for x in trace):
            raise ValueError("Cannot project a precontact correction from an assisted trace")
        gsteps,hsteps=(x["steps"] for x in trace)
        gap=first_measured_deviation(gsteps,hsteps)
        evidence=approach_evidence(start,*trace,job["actor"],{j["actor"] for j in lane[1:]})
        status["approach_evidence"]=evidence
        joint=(evidence["path"] or {}).get("first_sustained_path_departure")
        departure=select_departure(joint,gsteps,hsteps,tool_fallback=tool_fallback)
        status["status"]="no_sustained_early_measured_deviation"
        if gap is None and departure is None:
            continue
        options,reason=admissible_windows(trace[1],start["stock"][job["actor"]][0],read_limits(urdf,ref["joint_names"]),
                                          boundaries=POSE_BOUNDARIES)
        if departure is not None:
            status.update(path_departure=departure,path_brackets=departure_brackets(departure,options),
                          path_window_reason=reason["status"])
            if side is not None and (window:=status["path_brackets"][side]) is not None:
                selected.append(sealed_window(status,window,side,start,ref,a,b,raw,hsteps,tool_fallback=tool_fallback))
        if gap is None:
            continue
        status["deviation"]=gap
        target_start=np.asarray(start["stock"][job["actor"]][0],dtype=float)
        choice=next((x for x in reversed(options) if x["prefix_steps"]>=gap["confirmed_step"] and
                     witness(gsteps,target_start,x["prefix_steps"]) is None),None)
        if choice is None:
            status.update(status="no_legal_handoff_after_deviation",window_reason=reason["status"])
            continue
        tick=choice["prefix_steps"]
        ga,ha=gsteps[tick-1],hsteps[tick-1]
        status.update(status="numerical_preview_only",prefix_steps=tick,brake=choice["checked_handoff"],
                      tcp_relative_position_gap_mm=float(1000*np.linalg.norm(relative_position(ga)-relative_position(ha))),
                      orientation_gap_deg=rotation_deg(unit_quat(ga),unit_quat(ha)),
                      time_to_earliest_logged_stop=choice["planned_stop_before"]-tick)
    if proof["terminal"] and (len(outcomes)!=len(approved) or {r["actor"] for r in outcomes}!=set(approved)):
        raise ValueError("Terminal source did not cover every original training column")
    return dict(completed=complete,terminal=proof["terminal"],counts=dict(Counter(x["status"] for x in outcomes)),
                protocol_sha256=digest(comparison/"protocol.json"),checkpoint_sha256=proof["checked_weight_sha256"],
                rows=outcomes,used_for_collection=False,physical_replays_executed=0),selected


def sealed_window(diagnostic,window,side,start,ref,expert,learner,raw,steps,*,tool_fallback=False):
    row=dict(window,actor=diagnostic["actor"],sku=diagnostic["sku"],initial_fingerprint=start,
             source_sha256=ref["sha256"],geometry_trace=expert["trace"],geometry_trace_sha256=sha256(raw[0]).hexdigest(),
             learned_trace=learner["trace"],learned_trace_sha256=sha256(raw[1]).hexdigest(),
             path_departure=diagnostic["path_departure"],departure_side=side,
             selection_protocol=TOOL_FALLBACK_WITNESS if tool_fallback else PATH_DEPARTURE_WITNESS,
             terminal_source=True,brake_handoff=True,expected_frames=steps[:window["prefix_steps"]])
    prefix_steps(row)
    return row


def preview(capture,rebuilt,comparison,urdf,tool_fallback=False):
    report,_=_review(capture,rebuilt,comparison,urdf,comparison.parent/"fit",tool_fallback=tool_fallback)
    return report


def seal_departure_candidates(comparison,rebuilt,urdf,fit,side,*,tool_fallback=False):
    if side not in PATH_DEPARTURE_SIDES:
        raise ValueError("Specify exactly one departure side for a physical collection")
    report,selected=_review(None,rebuilt,comparison,urdf,fit,side,tool_fallback=tool_fallback)
    chosen={r["actor"]:r for r in selected}
    rows=[chosen.get(r["actor"],dict(r,status="not_selected_for_departure_side")) for r in report["rows"]]
    return dict(protocol=TOOL_FALLBACK_WITNESS if tool_fallback else PATH_DEPARTURE_WITNESS,
                terminal_source=True,departure_side=side,physically_certified=0,
                rows=rows,checkpoint_sha256=report["checkpoint_sha256"],comparison_sha256=report["protocol_sha256"],
                manifest_sha256=digest(rebuilt/"training_manifest.json"),urdf_sha256=digest(urdf),
                source_comparison=str(comparison),source_fit=str(fit),source_urdf=str(urdf))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",type=Path,help="Verified training view; defaults to the frozen fit's sibling view")
    p.add_argument("--tool-fallback",action="store_true")
    for arg in ("rebuilt","comparison","urdf"):
        p.add_argument("--"+arg,type=Path,required=True)
    print(json.dumps(preview(**vars(p.parse_args())),indent=2))
