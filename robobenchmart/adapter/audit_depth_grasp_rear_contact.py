"""Separate logged robot/stock contacts from unexplained rear-stock motion."""

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path

from audit_depth_grasp_rollout_comparison import audit as audit_rollout
from audit_depth_grasp_row_progress import failure_stage
from depth_grasp_target_anchor import digest, load


def contact_evidence(trace, target, rear):
    if not rear or target in rear:
        raise ValueError("Rear stock must exclude the picked instance")
    steps=trace["steps"]
    last=steps[-1] if steps else {}
    guard=list(last.get("contacts",[]))
    guard_evidence=dict(terminal_guard_contact_step=last["step"] if guard else None,
                        terminal_guard_contacts=guard)
    report=trace["stock_contacts"]
    window=report["last_substeps"] if report is not None else []
    if not window:
        return dict(evidence="guarded_contact_without_resolved_impulse" if guard else "contact_trace_unavailable",
                    **guard_evidence)
    if (not steps or [x["substep"] for x in window]!=list(range(window[0]["substep"],report["total_substeps"]+1))
            or any(x["control_step"]>last["step"] for x in window)):
        raise ValueError("Incomplete or out-of-order terminal contact window")
    max_stock,max_fixture=(report[k] for k in ("max_robot_stock_impulse_ns","max_robot_fixture_impulse_ns"))
    if any(not isfinite(x) or x<0 for x in (max_stock,max_fixture)):
        raise ValueError("Invalid contact impulse")
    contacts={}
    for frame in window:
        for entry in frame["contacts"]:
            pair=set(entry["pair"])
            impulse=entry["impulse_ns"]
            if len(pair)!=2 or not isfinite(impulse) or impulse<=0:
                raise ValueError("Invalid contact observation")
            if entry["robot"]:
                group="robot_rear" if pair&rear else "robot_front" if target in pair else "robot_fixture_or_other"
            elif target in pair and pair&rear:
                group="front_rear"
            else:
                continue
            item=contacts.setdefault(group,dict(peak_ns=0.,first_substep=frame["substep"],
                                                 first_control_step=frame["control_step"]))
            item["peak_ns"]=max(item["peak_ns"],impulse)

    order=None
    if "robot_front" in contacts and "front_rear" in contacts:
        front=contacts["robot_front"]["first_substep"]
        rear_step=contacts["front_rear"]["first_substep"]
        order=("robot_front_first" if front<rear_step else "front_rear_first" if rear_step<front else "same_substep")
    if "robot_rear" in contacts:
        evidence="robot_rear_contact"
    elif "robot_front" in contacts and "front_rear" in contacts:
        evidence="robot_front_and_front_rear_contacts"
    elif guard:
        evidence="guarded_contact_without_resolved_impulse"
    elif max_stock==0 and max_fixture==0:
        evidence="no_measured_robot_stock_or_fixture_impulse"
    else:
        evidence="no_resolved_contact_pattern"
    return dict(evidence=evidence,window_control_steps=[window[0]["control_step"],window[-1]["control_step"]],
                maximum_robot_stock_impulse_ns=max_stock,maximum_robot_fixture_impulse_ns=max_fixture,
                terminal_window_contacts=contacts,terminal_window_front_contact_order=order,**guard_evidence)


def audit(comparison, rebuilt, *, fit=None):
    bound=audit_rollout(comparison,fit=fit)
    p=load(comparison/"protocol.json")
    manifest=load(rebuilt/"training_manifest.json")
    if (manifest["capture_protocol_sha256"]!=p["rebuilt_provenance_sha256"]
            or p["rebuilt_provenance_sha256"]!=digest(rebuilt/"collection/protocol.json")):
        raise ValueError("Comparison does not use the supplied certified training scene")
    trained={x["job"]["actor"] for x in manifest["examples"]}
    results=[]
    for i,lane in enumerate(p["lanes"][:bound["counts"].get("completed",0)]):
        first=lane[0]
        path=f"level_{first['level']}_column_{first['column']:02d}.json"
        group=comparison/"learned"
        trial=load(group/path)
        if failure_stage(trial)!="rear_stock_guard":
            continue
        pick=trial["rows"][-1]
        if Path(pick["trace"]).name!=pick["trace"]:
            raise ValueError("Invalid trace pathname")
        trace=load(group/pick["trace"])
        pair=bound["guarded_comparisons"][i]
        same_start=any(x["matched_start"] and x["actor"]==pick["actor"] for x in pair["comparisons"])
        step=trace["steps"][-1]
        results.append(dict(sku=first["sku"],row=pick["row"],split=pair["split"],fixed_training_member=pick["actor"] in trained,
            strict_geometry_pass=pair["geometry_pass"],same_start=same_start,guard_step=step["step"],guard_phase=step["phase"],
            **contact_evidence(trace,pick["actor"],set(pick["future_pose_peaks_m_deg"]))))
    counts=Counter(x["evidence"] for x in results)
    return dict(terminal=bound["terminal"],completed=bound["counts"].get("completed",0),counts=counts,rows=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("comparison","rebuilt","fit"):
        parser.add_argument("--"+name,type=Path,required=name!="fit")
    print(json.dumps(audit(**vars(parser.parse_args())),indent=2))
