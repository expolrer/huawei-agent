"""Offline encoder replay only. No target pose or contact impulse enters the correction."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as et

import numpy as np
from audit_seated_release import reference_origins


from can_pad_feedback import midpoint_shift, encoder_rl


def lift_pad_residual(view):
    """Offline Fetch audit: subtract encoder midpoint travel from palm-frame translation."""
    from dataset_station import FINGERS
    initial=encoder_rl(FINGERS,view["preload_trace"][-1]["measured_m"])
    trace=view["lift_force_trace"]
    if not trace or len(trace)!=view["lift_commands"]:
        raise ValueError("incomplete lift trace")
    rows=[]
    for i,t in enumerate(trace,1):
        p=np.asarray(t["motion"]["translation_in_palm_m"],float)
        if i!=t["command"] or p.shape!=(3,) or not np.isfinite(p).all():
            raise ValueError("invalid lift sample")
        # Fetch URDF: right finger travels along +Y, left along -Y.
        shift=midpoint_shift(initial,encoder_rl(FINGERS,t["measured_jaws_m"]))
        residual=float(np.linalg.norm(p-[0.,shift,0.]))
        rows.append(dict(command=i,midpoint_m=float(shift),palm_y_m=float(p[1]),residual_m=residual))
    return dict(peak_residual_m=max(r["residual_m"] for r in rows),rows=rows)


def replay(fk, settled, trace):
    start = fk(settled)
    direction = start[2]-start[1]
    if not .03 < np.linalg.norm(direction) < .15 or not trace:
        raise ValueError("invalid opening reference")
    axis = direction/np.linalg.norm(direction)
    # Solve a translation of all three origins without changing the measured opening.
    q = np.asarray(settled["arm_rad"])
    jac = np.stack([(fk(dict(settled, arm_rad=q+d))-start).ravel()/1e-5
                    for d in np.eye(7)*1e-5], axis=1)
    unit = np.linalg.lstsq(jac, np.tile(axis,3), rcond=1e-5)[0]
    if np.max(abs(jac@unit-np.tile(axis,3))) > .001:
        raise ValueError("infeasible lateral correction")
    rows = []
    previous = np.zeros(7)
    for i, row in enumerate(trace,1):
        dx = midpoint_shift(settled["jaws_m"], row["jaws_m"])
        delta = dx*unit
        actual = fk(row)
        corrected = fk(dict(row, arm_rad=np.asarray(row["arm_rad"])+delta))
        delayed = fk(dict(row, arm_rad=np.asarray(row["arm_rad"])+previous))
        def metric(positions):
            shift = (positions-start)[1:]@axis
            return [shift.mean(), -shift[0], shift[1]]
        rows.append(dict(command=i, correction_m=dx, delta_rad=delta.tolist(),
                         original=metric(actual), adjusted=metric(corrected), delayed=metric(delayed),
                         vertical_error_m=max(abs(corrected[:,2]-actual[:,2]))))
        previous = delta
    return rows


def audit(root, digest):
    raw = (root/"full_shelf_visual_readback.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("receipt changed")
    trial, = json.loads(raw)["trials"]
    report = trial["active_view"]["second_grasp"]["landing_trial"]
    joints = {j.get("name"):j for j in et.parse(root/"fetch_basket_lift800.urdf").findall("joint")}
    def fk(sample):
        return reference_origins(joints, trial["station"]["arm_joints"], sample)
    # StationHold stores the two archived runs in dataset_station.FINGERS order.
    def normalized(sample):
        labels = ("l_gripper_finger_joint","r_gripper_finger_joint")
        return dict(sample,jaws_m=encoder_rl(labels,sample["jaws_m"]))
    rows = replay(fk, normalized(report["descent"]["settled_state"]),
                  [normalized(row) for row in report["unload"]["trace"]])
    delta = np.vstack([np.zeros(7),*[r["delta_rad"] for r in rows]])
    summary = dict(case=trial["case"], commands=len(rows), sha256=digest,
                   peak_delta_rad=np.max(abs(delta)),
                   peak_step_rad=np.max(abs(np.diff(delta,axis=0))),
                   peak_vertical_change_um=max(r["vertical_error_m"] for r in rows)*1e6)
    for key in ["original","adjusted","delayed"]:
        points = np.array([r[key] for r in rows])*1e6
        summary[key] = dict(peak_midpoint_drift_um=max(abs(points[:,0])),
                            final_outward_rl_um=points[-1,1:].tolist(),
                            worst_outward_um=points[:,1:].min())
    return summary


if __name__ == "__main__":
    import sys
    print(json.dumps(audit(Path(sys.argv[1]),sys.argv[2]), allow_nan=False))
