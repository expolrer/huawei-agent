"""Independently check saved motion and clearance evidence for fixed-station lanes."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path


def rotation_deg(a,b):
    if len(a)!=4 or len(b)!=4:
        raise ValueError("Invalid logged base quaternion")
    a,b=tuple(map(float,a)),tuple(map(float,b))
    na,nb=math.hypot(*a),math.hypot(*b)
    if not (math.isfinite(na) and math.isfinite(nb) and na>0. and nb>0.):
        raise ValueError("Invalid logged base quaternion")
    a,b=tuple(x/na for x in a),tuple(y/nb for y in b)
    # A chord of the unit quaternion sphere stays accurate near zero angle.
    chord=min(math.hypot(*(x-y for x,y in zip(a,b))),math.hypot(*(x+y for x,y in zip(a,b))))
    return math.degrees(4.*math.asin(min(1.,.5*chord)))


def finite(values):
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Nonfinite motion evidence")


def verify_pass(root,lane,record,protocol):
    if len(lane)!=3 or record["reset_after_start"] or len(record["rows"])!=3:
        raise ValueError("Passing lane was reset or did not verify three picks")
    return _verify_held_rows(root,lane,record,protocol,record["rows"],require_full_close=True)


def inspect_held_prefix(root,lane,record,protocol):
    """Report contiguous partial exits; never grant a formal whole-column pass."""
    rows=record["rows"]
    if len(lane)!=3 or len(rows)>3 or record["reset_after_start"]:
        raise ValueError("Partial exit evidence requires the intact three-row lane")
    physical=strict=0
    physical_rejection=close_rejection=None
    for index,row in enumerate(rows):
        if not row["held_clear"]:
            break
        prefix=rows[:index+1]
        try:
            _verify_held_rows(root,lane,record,protocol,prefix,require_full_close=False)
        except ValueError as exc:
            physical_rejection=str(exc)
            break
        physical=index+1
        if close_rejection is None:
            try:
                _verify_held_rows(root,lane,record,protocol,prefix,require_full_close=True)
            except ValueError as exc:
                close_rejection=str(exc)
            else:
                strict=physical
    return dict(physical_held_exits=physical,strict_held_exits=strict,
                physical_rejection=physical_rejection,strict_rejection=close_rejection)


def _verify_held_rows(root,lane,record,protocol,rows,*,require_full_close):
    base_anchor=None
    peaks=[0.,0.,0.]
    stock_peaks=[0.,0.]
    for index,(job,pick) in enumerate(zip(lane,rows)):
        if (not pick["held_clear"] or pick.get("error") or pick["actor"]!=job["actor"]
                or pick["row"]!=job["row"] or pick["from_live_scene"]!=(index>0)
                or pick.get("retired_after_verified_exit",False)!=(index<2)):
            raise ValueError("Pick identity or order does not match uninterrupted lane")
        filename=pick["trace"]
        if Path(filename).name!=filename:
            raise ValueError("Unexpected trace path")
        trace=json.loads((root/filename).read_text())
        frames=trace["steps"]
        transition=trace.get("between_pick_transition",[])
        if protocol.get("requires_physical_return_to_arrival"):
            if index and not transition:
                raise ValueError("Missing physical return between picks")
            if not index and transition:
                raise ValueError("Unexpected return before the first pick")
            if index:
                returned=pick.get("arrival_return") or {}
                if (returned.get("ticks")!=len(transition) or not returned.get("executed") or
                        not all(f.get("event") and not f["event"]["held"] for f in transition)):
                    raise ValueError("Unverified or carrying-object arrival return")
                home=record["measured_arrival_home"]
                actual=pick["initial_fingerprint"]["arm"]
                finite([*home,*actual])
                if (len(home)!=8 or len(actual)!=8 or max(abs(a-b) for a,b in zip(home[:7],actual[:7]))>.012 or
                        abs(home[7]-actual[7])>.002):
                    raise ValueError("The next pick did not start at the measured arrival hand pose")
                protected=pick["transition_future_pose_peaks_m_deg"]
                if set(protected)!={j["actor"] for j in lane[index:]}:
                    raise ValueError("Return did not protect all the still-unpicked objects")
                for shift,angle in protected.values():
                    finite([shift,angle])
                    stock_peaks=[max(stock_peaks[0],shift),max(stock_peaks[1],angle)]
        if len(frames)<6 or len(frames)!=pick["steps"]:
            raise ValueError("Incomplete per-pick evidence")
        if not all(f.get("completed_guard_step") and f.get("event") and f["event"]["held"]
                   and f["event"]["clearance_m"]>=.017 and not f["event"]["target_neighbor_contact"]
                   for f in frames[-6:]):
            raise ValueError("Last six steps do not prove held and clear withdrawal")
        for f in transition+trace["preparation"]+frames:
            xyz,q,lift=f["base_xyz"],f["base_quat"],f["lift_m"]
            finite([*xyz,*q,lift])
            if base_anchor is None:
                base_anchor=(xyz,q,lift)
            delta=math.dist(base_anchor[0][:2],xyz[:2])
            rz=rotation_deg(base_anchor[1],q)
            dl=abs(base_anchor[2]-lift)
            peaks=[max(old,new) for old,new in zip(peaks,(delta,rz,dl))]
            if (f["max_base_drift_m"]>.012 or f["max_lift_drift_m"]>.006
                    or not f["completed_guard_step"] or f["contacts"]):
                raise ValueError("Passing lane contains a rejected control step")
            if f["phase"]>=2 and (not f["event"]["held"] or (require_full_close and f["command_gripper"]>-.99)):
                raise ValueError("Withdrawal contains an open or unheld step")
        future=pick["future_pose_peaks_m_deg"]
        if set(future)!={j["actor"] for j in lane[index+1:]}:
            raise ValueError("Missing evidence for a later physical instance")
        for shift,angle in future.values():
            finite((shift,angle))
            stock_peaks=[max(stock_peaks[0],shift),max(stock_peaks[1],angle)]
    if (stock_peaks[0]>protocol["maximum_future_translation_m"]
            or stock_peaks[1]>protocol["maximum_future_rotation_deg"]
            or peaks[0]>.012 or peaks[1]>protocol["maximum_base_rotation_deg"] or peaks[2]>.006):
        raise ValueError("Cross-pick stock or base changes exceed the fixed-position tolerances")
    return dict(max_saved_base_xy_m=peaks[0],max_saved_base_rotation_deg=peaks[1],max_saved_lift_m=peaks[2],
                max_later_stock_shift_m=stock_peaks[0],max_later_stock_rotation_deg=stock_peaks[1])


def select_capture_lanes(protocol, coverage, validation):
    """Keep entire validation columns out of prospective training recordings."""
    held_out = {(x["job"]["level"], x["job"]["column"]) for x in validation}
    verified = {(x["level"], x["column"], x["sku"]) for x in coverage["lanes"]
                if x["result"] == "verified_three_picks"}
    selected = []
    for lane in protocol["lanes"]:
        first = lane[0]
        key = first["level"], first["column"]
        if key not in held_out and (*key, first["sku"]) in verified:
            selected.append(lane)
    return selected, sorted(held_out)


def corrected_scene_training_gate(records, validation_columns):
    forbidden={tuple(x) for x in validation_columns}
    groups={}
    unique=set()
    for record in records:
        job=record["job"]
        key=job["level"],job["column"]
        ident=job["actor"]
        if key in forbidden or ident in unique or job["split"]!="train":
            raise ValueError("Corrected scene has a duplicate or validation recording")
        unique.add(ident)
        groups.setdefault(key,[]).append(job["row"])
    if any(sorted(rows)!=[1,2,3] for rows in groups.values()):
        raise ValueError("Training cannot include a partial sequence")
    levels=sorted({level for level,_ in groups})
    return len(groups)>=6 and levels==[2,3,4],len(groups),levels


def matched_prefix_mae(reference, candidate, steps=60):
    """Do not let an early guard stop change the denominator of the trajectory comparison."""
    if steps<=0:
        raise ValueError("Prefix length must be positive")
    if (len(reference)<steps or len(candidate)<steps or
            not all(f.get("completed_guard_step") for f in reference[:steps]+candidate[:steps])):
        return None
    result={}
    for key in ("command_arm","measured_arm"):
        values=[]
        for a,b in zip(reference[:steps],candidate[:steps],strict=True):
            x,y=a[key],b[key]
            if len(x)!=7 or len(y)!=7:
                raise ValueError("Invalid arm trace shape")
            finite([*x,*y])
            values.extend(abs(v-w) for v,w in zip(x,y))
        result[f"{key}_mae_rad"]=math.fsum(values)/(7*steps)
    return result


def paired_stock_differential(active, idle, translation_limit_m=.002, rotation_limit_deg=2.):
    if len(active)!=len(idle) or not active:
        raise ValueError("Both trials require the same physics substep prefix")
    peaks={n:[0.,0.] for n in active[0]}
    first=None
    for substep,(a,b) in enumerate(zip(active,idle,strict=True),1):
        if a.keys()!=peaks.keys() or b.keys()!=peaks.keys():
            raise ValueError("Paired traces changed the observed physical entities")
        for n,(p,q) in a.items():
            p0,q0=b[n]
            m,deg=math.dist(p0,p),rotation_deg(q0,q)
            finite([m,deg])
            peaks[n]=[max(m,peaks[n][0]),max(deg,peaks[n][1])]
            if first is None and (m>translation_limit_m or deg>rotation_limit_deg):
                first=dict(substep=substep,actor=n,differential_shift_m=m,differential_rotation_deg=deg)
    return dict(substeps=len(active),differential_peaks_m_deg=peaks,first_differential_limit=first)


def summarize(root):
    protocol=json.loads((root/"protocol.json").read_text())
    declared=protocol["lanes"]
    if not protocol["all_fixed_stock_columns"] or len(declared)!=36:
        raise ValueError("Expected all 36 original columns")
    keys=[(lane[0]["level"],lane[0]["column"],lane[0]["sku"]) for lane in declared]
    if len(set(keys))!=36 or len({j["actor"] for lane in declared for j in lane})!=108:
        raise ValueError("Duplicate or missing planned physical shelf instances")
    summary=root/"summary.json"
    observed=json.loads(summary.read_text()) if summary.is_file() else []
    output=[]
    for i,one in enumerate(observed):
        key=tuple(one[k] for k in ("level","column","sku"))
        if key!=keys[i]:
            raise ValueError("Coverage does not match the saved evaluation order")
        row=dict(level=key[0],column=key[1],sku=key[2],picks_verified=sum(x["held_clear"] for x in one["rows"]))
        if one["completed_without_prior_row_disturbance"]:
            try:
                row.update(verify_pass(root,declared[i],one,protocol),result="verified_three_picks")
            except (ValueError,TypeError,KeyError,OSError) as e:
                row.update(result="pass_evidence_incomplete",error=str(e))
        else:
            attempt=one["rows"][-1] if one["rows"] else None
            reason=(attempt.get("error") if attempt else None) or one.get("error")
            row.update(result="incomplete_sequence",first_failed_row=attempt["row"] if attempt else None,error=reason)
        output.append(row)
    receipt=root/"finished.json"
    terminal=json.loads(receipt.read_text()) if receipt.is_file() else None
    if terminal is not None and (len(output)!=36 or terminal["lanes"]!=len(output)):
        raise ValueError("Terminal receipt has incomplete lane coverage")
    return dict(expected_columns=36,observed_columns=len(output),terminal=terminal is not None,
                counts=dict(Counter(r["result"] for r in output)),lanes=output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comparison",type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(summarize(args.comparison),indent=2))
