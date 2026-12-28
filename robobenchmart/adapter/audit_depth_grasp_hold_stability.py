"""Read closed-loop traces and separate grasp flags from a physically stable pickup."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from depth_grasp_target_anchor import digest, load


WINDOW = 6
HZ = 20
WITHDRAWAL_STEPS = 8


def first_hold_window(steps):
    streak = 0
    for i, frame in enumerate(steps):
        event = frame.get("event")
        valid = frame["completed_guard_step"] and event and event["held"] and not frame["contacts"]
        streak = streak+1 if valid else 0
        if streak == WINDOW:
            start = i+1-WINDOW
            xs = steps[start:i+1]
            tcp, quat, stock, command, aperture = (np.asarray([x[k] for x in xs],dtype=float) for k in
                ("measured_tcp_xyz","measured_tcp_quat","target_xyz","command_gripper","measured_gripper"))
            if not all(np.isfinite(x).all() for x in (tcp,quat,stock,command,aperture)):
                raise ValueError("Cannot assess a nonfinite grasp trace")
            if tcp.shape!=(WINDOW,3) or stock.shape!=tcp.shape or quat.shape!=(WINDOW,4):
                raise ValueError("Expected one measured TCP and target position per control step")
            local = Rotation.from_quat(quat[:,[1,2,3,0]]).inv().apply(stock-tcp)
            later = next((j for j in range(i+1,len(steps)) if steps[j].get("event")
                          and not steps[j]["event"]["held"]),None)
            return dict(first_step=start+1,last_step=i+1,
                        target_origin_slip_in_tool_m=float(np.linalg.norm(local-local[0],axis=1).max()),
                        tcp_speed_peak_m_s=float(np.linalg.norm(np.diff(tcp,axis=0),axis=1).max()*HZ),
                        gripper_command_min=float(command.min()),gripper_command_max=float(command.max()),
                        gripper_aperture_span_m=float(np.ptp(aperture)),
                        later_loss_step=None if later is None else later+1,
                        later_loss_gripper_command=None if later is None else steps[later]["command_gripper"])
    return None


def loss_timeline(steps, hold):
    """Separate observations made before a measured loss from the loss tick itself."""
    if hold is None or hold["later_loss_step"] is None:
        return None
    first,last,loss=(hold[k] for k in ("first_step","last_step","later_loss_step"))
    if not 1<=first<=last<loss<=len(steps) or last-first+1!=WINDOW:
        raise ValueError("Loss is outside the measured hold trace")
    rows=steps[last-1:loss]
    if (any(not r.get("completed_guard_step") or not (r.get("event") or {}).get("held") for r in rows[:-1])
            or not rows[-1].get("completed_guard_step") or rows[-1]["event"]["held"]):
        raise ValueError("Loss timeline contains an unobserved or interrupted hold")
    tcp,quat,stock,cmd,opening=(np.asarray([r[k] for r in rows],dtype=float) for k in
        ("measured_tcp_xyz","measured_tcp_quat","target_xyz","command_gripper","measured_gripper"))
    if (tcp.shape!=stock.shape or tcp.shape!=(len(rows),3) or quat.shape!=(len(rows),4)
            or cmd.shape!=opening.shape or cmd.shape!=(len(rows),)
            or not all(np.isfinite(x).all() for x in (tcp,quat,stock,cmd,opening))):
        raise ValueError("Invalid loss trajectory observations")
    local=Rotation.from_quat(quat[:,[1,2,3,0]]).inv().apply(stock-tcp)
    slip=np.linalg.norm(local-local[0],axis=1)
    return dict(
        confirmed_hold_step=last,loss_step=loss,
        first_exit_command_step=next((last+i for i,r in enumerate(rows[1:-1],1) if r["phase"]==2),None),
        gripper_command_range_before_loss=[float(cmd[:-1].min()),float(cmd[:-1].max())],
        largest_opening_from_confirmed_hold_m=float(max(opening[:-1]-opening[0])),
        aperture_at_confirmed_hold_m=float(opening[0]),aperture_last_held_m=float(opening[-2]),
        aperture_at_loss_m=float(opening[-1]),gripper_command_at_loss=float(cmd[-1]),
        peak_tool_relative_slip_before_loss_m=float(slip[:-1].max()),
        tool_relative_slip_at_loss_m=float(slip[-1]),
        tcp_displacement_before_loss_m=float(np.linalg.norm(tcp[-2]-tcp[0])),
        target_displacement_before_loss_m=float(np.linalg.norm(stock[-2]-stock[0])))


def withdrawal_onset(steps, hold):
    """Measure the first 0.4 s after verified grasp, before any rejected tick."""
    if hold is None:
        return None
    last = hold["last_step"]
    if not 1 <= last <= len(steps):
        raise ValueError("Hold is outside the measured withdrawal trace")
    held = []
    for frame in steps[last-1:last+WITHDRAWAL_STEPS]:
        event = frame.get("event")
        if not (frame["completed_guard_step"] and event and event["held"]):
            break
        held.append(frame)
    active = max(0, len(held)-1)
    if active != WITHDRAWAL_STEPS:
        return dict(confirmed_hold_step=last, observed_steps=active, complete_window=False)

    arm, tcp, quat, target, accel = (np.asarray([f[k] for f in held], dtype=float) for k in
        ("command_arm", "measured_tcp_xyz", "measured_tcp_quat", "target_xyz", "max_command_acceleration"))
    clearance = np.asarray([f["event"]["clearance_m"] for f in held], dtype=float)
    n = len(held)
    if (arm.shape!=(n,7) or tcp.shape!=(n,3) or quat.shape!=(n,4) or target.shape!=tcp.shape
            or accel.shape!=(n,) or (accel<0).any() or clearance.shape!=(n,)
            or not all(np.isfinite(x).all() for x in (arm,tcp,quat,target,accel,clearance))):
        raise ValueError("Invalid post-hold arm or target measurements")
    local = Rotation.from_quat(quat[:,[1,2,3,0]]).inv().apply(target-tcp)
    return dict(confirmed_hold_step=last, observed_steps=active, complete_window=True,
                maximum_command_speed_rad_s=float(np.abs(np.diff(arm,axis=0)).max()*HZ),
                maximum_command_acceleration_rad_s2=float(accel[1:].max()),
                maximum_tcp_step_m=float(np.linalg.norm(np.diff(tcp,axis=0),axis=1).max()),
                clearance_gain_m=float(clearance[-1]-clearance[0]),
                minimum_clearance_increment_m=float(np.diff(clearance).min()),
                peak_tool_relative_slip_m=float(np.linalg.norm(local-local[0],axis=1).max()))


def guarded_withdrawal_metrics(steps):
    """Separate the existing full-close command check from physical grip evidence."""
    rows = [f for f in steps if f["phase"]>=2]
    if len(rows)<WINDOW or any(not f["completed_guard_step"] or not f.get("event") or not f["event"]["held"]
                               or f["contacts"] for f in rows):
        raise ValueError("Expected the physically verified held withdrawal, not a failed grasp")
    tcp, quat, stock, command, aperture = (np.asarray([f[k] for f in rows],dtype=float) for k in
        ("measured_tcp_xyz","measured_tcp_quat","target_xyz","command_gripper","measured_gripper"))
    n=len(rows)
    if (tcp.shape!=(n,3) or stock.shape!=tcp.shape or quat.shape!=(n,4)
            or command.shape!=(n,) or aperture.shape!=command.shape
            or not all(np.isfinite(x).all() for x in (tcp,quat,stock,command,aperture))):
        raise ValueError("Invalid physical withdrawal command or state")
    local=Rotation.from_quat(quat[:,[1,2,3,0]]).inv().apply(stock-tcp)
    return dict(withdrawal_steps=n,above_full_close_steps=[f["step"] for f in rows if f["command_gripper"]>-.99],
                positive_open_commands=int(np.count_nonzero(command>0)),maximum_gripper_command=float(command.max()),
                aperture_increase_from_withdrawal_start_m=float(aperture.max()-aperture[0]),
                peak_tool_origin_slip_m=float(np.linalg.norm(local-local[0],axis=1).max()))


def strict_gap(comparison):
    from audit_depth_grasp_row_progress import progress

    comparison=Path(comparison)
    scanned=progress(comparison)
    output=[]
    for entry in scanned["rows"]:
        n=entry["physical_held_exits"]
        if not n:
            continue
        folder=comparison/"learned"
        record=load(folder/f"level_{entry['level']}_column_{entry['column']:02d}.json")
        for row in record["rows"][:n]:
            filename=Path(row["trace"])
            if filename.name!=str(filename) or not row["held_clear"]:
                raise ValueError("Probe needs verified held-clear rows in their original order")
            metrics=guarded_withdrawal_metrics(load(folder/filename)["steps"])
            in_strict_prefix=row["row"]<=entry["strict_held_exits"]
            if in_strict_prefix and metrics["above_full_close_steps"]:
                raise ValueError("Strict record cannot contain a non-full-close withdrawal")
            output.append(dict(sku=entry["sku"],row=row["row"],in_verified_strict_prefix=in_strict_prefix,**metrics))
    return dict(columns=scanned["completed_columns"],terminal=scanned["terminal"],
                simulator_actions_executed=0,rows=output)


def reference_windows(rebuilt):
    root = rebuilt/"collection"
    receipt = load(root/"finished.json")
    records = load(rebuilt/"training_manifest.json")["examples"]
    if len(records)!=receipt["verified"]*3:
        raise ValueError("Unexpected certified reference coverage")
    measured = []
    for r in records:
        source = Path(r["file"])
        j = r["job"]
        d = root/f"level_{j['level']}_column_{j['column']:02d}"
        lane = load(d/"lane.json")
        pick = lane["rows"][j["row"]-1]
        if (not lane["completed_without_prior_row_disturbance"] or pick["actor"]!=j["actor"]
                or not pick["held_clear"] or digest(source)!=r["sha256"]):
            raise ValueError("Invalid certified reference trajectory")
        m = first_hold_window(load(d/pick["trace"])["steps"])
        if m is None:
            raise ValueError("Missing physical hold in certified demonstration")
        measured.append(m)
    return measured


def audit(rebuilt, comparison):
    references = reference_windows(rebuilt)
    bands = {k:float(max(x[k] for x in references)) for k in ("target_origin_slip_in_tool_m","tcp_speed_peak_m_s")}
    plan = load(comparison/"protocol.json")
    rows = load(comparison/"summary.json")
    results = []
    for i, row in enumerate(rows):
        first = plan["lanes"][i][0]
        if any(row[k]!=first[k] for k in ("level","column","sku")):
            raise ValueError("Comparison row does not match protocol")
        name = f"level_{row['level']}_column_{row['column']:02d}.json"
        for group in ("geometry","learned"):
            folder = comparison/group
            trial = load(folder/name)
            for rec in trial["rows"]:
                if rec["actor"]!=plan["lanes"][i][rec["row"]-1]["actor"]:
                    raise ValueError("Observed wrong target")
                steps = load(folder/rec["trace"])["steps"]
                metrics = first_hold_window(steps)
                if metrics is None:
                    continue
                results.append(dict(sku=row["sku"],row=rec["row"],group=group,held_clear=rec["held_clear"],
                                    exceeds_reference_window=[k for k,v in bands.items() if metrics[k]>v],
                                    withdrawal_onset=withdrawal_onset(steps,metrics),
                                    loss_timeline=loss_timeline(steps,metrics) if rec.get("end_reason")=="lost_hold"
                                    or "lost physical grasp" in (rec.get("error") or "") else None,**metrics))
    return dict(completed_columns=len(rows),reference_episodes=len(references),empirical_reference_max= bands,
                changes_policy=False,physical_acceptance=False,observed_holds=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuilt",type=Path)
    p.add_argument("--comparison",type=Path,required=True)
    p.add_argument("--strict-gap",action="store_true")
    args=p.parse_args()
    if args.strict_gap:
        result=strict_gap(args.comparison)
    elif args.rebuilt is not None:
        result=audit(args.rebuilt,args.comparison)
    else:
        p.error("--rebuilt is required for hold stability comparison")
    print(json.dumps(result,indent=2))
