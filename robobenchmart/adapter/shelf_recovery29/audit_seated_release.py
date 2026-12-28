"""Offline FK and deck impulse timeline for recorded Fetch release attempts."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as et

import numpy as np
from scipy.spatial.transform import Rotation

from check_can_release_pair import read
from recovery_acceptance import full_shelf_release_score


def reference_frames(joints, arm, sample):
    """Reference origins relative to the locked torso, not physical contact points."""
    fingers = ("r_gripper_finger_joint", "l_gripper_finger_joint")
    positions = dict(zip(arm, sample["arm_rad"], strict=True))
    positions.update(zip(fingers, sample["jaws_m"], strict=True))
    frames = {"torso_lift_link": np.eye(4)}
    for name in (*arm, "gripper_axis", *fingers):
        joint = joints[name]
        origin = joint.find("origin")
        local = np.eye(4)
        local[:3,3] = np.fromstring(origin.get("xyz"), sep=" ")
        angles = np.fromstring(origin.get("rpy","0 0 0"), sep=" ")
        local[:3,:3] = Rotation.from_euler("xyz", angles).as_matrix()
        if joint.get("type") != "fixed":
            delta = positions[name]*np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            if joint.get("type") == "prismatic":
                local[:3,3] += local[:3,:3] @ delta
            elif joint.get("type") in ("continuous","revolute"):
                local[:3,:3] = local[:3,:3] @ Rotation.from_rotvec(delta).as_matrix()
            else:
                raise ValueError(name)
        frames[joint.find("child").get("link")] = frames[joint.find("parent").get("link")] @ local
    return frames


def reference_origins(joints, arm, sample):
    frames = reference_frames(joints,arm,sample)
    return np.array([frames[n][:3,3] for n in ("gripper_link","r_gripper_finger_link","l_gripper_finger_link")])


def heights(joints, arm, sample):
    return reference_origins(joints, arm, sample)[:,2]


def reverse_preload(report):
    """Estimate compliance from this grasp, then test against unseen unload steps."""
    trace = report["preload_trace"][::-1]
    drive = np.asarray([s["grip"] for s in trace])
    jaws = np.asarray([s["measured_m"] for s in trace])
    forces = np.asarray([[s[side]["force_n"] for side in ("left","right")] for s in trace])
    if (len(trace)<2 or not np.isfinite(np.c_[drive,jaws,forces]).all()
            or np.any(np.diff(drive)<0) or drive[0]>=drive[-1]):
        raise ValueError("invalid preload history")
    # At repeated endpoints keep the last measured state in acquisition order.
    drive, indices = np.unique(drive,return_index=True)
    table = np.c_[jaws,forces][indices]
    origin = report["descent"]["settled_state"]
    measured = np.r_[origin["jaws_m"],origin["left"]["force_n"],origin["right"]["force_n"]]
    anchor = report["yogurt_trim"]["trace"][-1]["grip"] if "yogurt_trim" in report else drive[0]
    if not np.isclose(origin["grip"],anchor,atol=1e-8,rtol=0) or not drive[0]<=anchor<=drive[-1]:
        raise ValueError("changed drive before handoff")
    delta = measured-np.array([np.interp(anchor,drive,col) for col in table.T])
    def predict(value):
        if not drive[0]<=value<=drive[-1]:
            raise ValueError("outside measured preload")
        return delta+np.asarray([np.interp(value,drive,col) for col in table.T])
    errors = []
    for row in report["unload"]["trace"]:
        if row["grip"] > drive[-1]:
            break
        errors.append(predict(row["grip"])-np.r_[row["jaws_m"],row["left"]["force_n"],row["right"]["force_n"]])
    result = dict(held_out_steps=len(errors),origin_offset_um=(delta[:2]*1e6).tolist(),preview_only=True)
    if errors:
        peak = np.max(np.abs(errors),axis=0)
        result.update(max_jaw_error_um=(peak[:2]*1e6).tolist(), max_force_error_n=peak[2:].tolist())
    for value in drive[drive>=anchor]:
        p = predict(value)
        if min(p[2:]) < 12:
            break
        result["last_predicted_above_12n"] = dict(grip=float(value),force_n=p[2:].tolist(),
            midpoint_change_mm=float((p[0]-p[1]-measured[0]+measured[1])*500))
    return result


def airborne_summary(log):
    rows = log["trace"]
    result = dict(count=len(rows), checks=[(x["step"],x["fit"]["status"],x["fit"].get("tilt_deg"))
                                         for x in log.get("observations",[])])
    if not rows:
        return result
    actual = np.array([row["jaws_m"] for row in rows])
    pred = np.asarray(log["predicted_m"])[[row["step"] for row in rows]]
    error = (actual-pred)*1e6
    forces = np.array([[row[k]["force_n"] for k in ("left","right")] for row in rows])
    result.update(last_step=rows[-1]["step"], end_force_n=forces[-1].tolist(),
                  minimum_n=float(forces.min()), peak_jaw_error_um=np.max(abs(error),axis=0).tolist(),
                  center_error_um=float((error[-1,0]-error[-1,1])/2),
                  peak_slip_mm=float(1000*max(row["motion"]["slip_m"] for row in rows)))
    return result


def vertical_load(ticks, hz):
    """Time average of signed vertical impulses; never a substitute for the support gate."""
    if not ticks or not np.isfinite(hz) or hz <= 0:
        raise ValueError("invalid load interval")
    rows = []
    for t in ticks:
        impulses = t["target_z_ns_audit_only"]
        pads = [n for n in impulses if n not in ("other","deck")]
        if len(pads) != 2:
            raise ValueError("expected two finger links")
        rows.append([hz*impulses["deck"],hz*sum(impulses[n] for n in pads),
                     hz*impulses["other"],sum(t["pad_on_target_z_n_audit_only"].values())])
    data = np.asarray(rows)
    if not np.isfinite(data).all() or any(b["tick"] != a["tick"]+1 for a,b in zip(ticks,ticks[1:])):
        raise ValueError("invalid load samples")
    deck, fingers, other, sensor = data.mean(axis=0)
    return dict(count=len(rows),mean_deck_n=deck,mean_pads_n=fingers,mean_other_n=other,
                mean_total_n=deck+fingers+other,mean_readback_n=sensor,
                zero_deck_count=int((data[:,0]==0).sum()),last_n=data[-1].tolist())


def support_distribution(rows):
    """Partition reported impulses by pad contact, independently of the threshold."""
    if not any("deck_vectors_audit_only" in t for t in rows):
        return None
    groups = {}
    for t in rows:
        points = t["deck_vectors_audit_only"]
        if not points or len(points)!=t["raw_deck_points_audit_only"]:
            raise ValueError("incomplete contact point list")
        vectors = np.array([p["impulse_ns"] for p in points])
        normals = np.array([p["normal"] for p in points])
        sizes = np.linalg.norm(vectors,axis=1)
        k = int(np.argmax(sizes))
        if (not np.isfinite(np.c_[vectors,normals]).all() or sizes[k]<=0 or
                not np.isclose(sizes[k],t["raw_deck_max_ns_audit_only"],atol=1e-8,rtol=1e-6)
                or not np.isclose(np.linalg.norm(normals[k]),1.,atol=1e-5)):
            raise ValueError("inconsistent contact vector readback")
        key = str(len(t["pad_guard_contacts_audit_only"]))
        group = groups.setdefault(key,dict(count=0,over_limit=0,peak_ns=0.,mean_peak_share=0.))
        group["count"] += 1
        group["over_limit"] += int(t["raw_deck_max_ns_audit_only"]>.015)
        group["mean_peak_share"] += sizes[k]/sizes.sum()
        if sizes[k]>group["peak_ns"]:
            normal = float(vectors[k]@normals[k])
            group.update(peak_ns=float(sizes[k]),tick=t["tick"],point=points[k],
                         normal_ns=normal,tangent_ns=float(np.linalg.norm(vectors[k]-normal*normals[k])),
                         active_points=int(np.count_nonzero(sizes>0)),share=float(sizes[k]/sizes.sum()))
    for item in groups.values():
        item["mean_peak_share"] /= item["count"]
    return groups


def pad_transitions(rows):
    """Use guard membership, not a second threshold on raw contact impulses."""
    if not any("pad_guard_contacts_audit_only" in t for t in rows):
        return None
    names = set(rows[0]["pad_peak_ns_audit_only"])
    previous = None
    free = 0
    events = []
    for i,t in enumerate(rows):
        pads = t["pad_peak_ns_audit_only"]
        active = set(t["pad_guard_contacts_audit_only"])
        if (len(names)!=2 or set(pads)!=names or not active<=names
                or t["tick"]!=rows[0]["tick"]+i
                or not all(np.isfinite(v) and v>=0 for v in pads.values())):
            raise ValueError("invalid pad evidence")
        free = 0 if active else free+1
        if previous is not None and active!=previous:
            def position(row):
                return np.asarray(row["actor_pose_slot"])[:3,3]
            delta = position(t)-position(rows[i-1])
            events.append(dict(tick=t["tick"],command=i//5+1,substep=i%5+1,
                               lost=sorted(previous-active),gained=sorted(active-previous),
                               peak_ns=pads,supported=t["on_deck_support"],
                               object_step_um=(delta*1e6).tolist(),
                               jaw_step_um=((np.asarray(t["jaws_m_audit_only"])-
                                             rows[i-1]["jaws_m_audit_only"])*1e6).tolist()))
        previous = active
    return dict(initial=rows[0]["pad_guard_contacts_audit_only"],events=events,
                final_free_ticks=free,continuous_support=all(t["on_deck_support"] for t in rows))


def comparison_evidence(trial, report, ticks):
    """Separate physical outcomes from the stimulus and active protection mode."""
    source = trial.get("disturbance_source","unverified")
    if any("impulse_shelf_ns" in e for e in trial.get("imposed_disturbance",[])):
        source = "external_impulse"
    result = dict(disturbance_source=source,diagnostic_only=(
        "deck_comparison" in report or "solver_diagnostic" in report))
    if "deck_comparison" not in report:
        return result
    counts = {}
    for row in ticks:
        if row["phase"] not in ("release","withdraw","standing"):
            continue
        peak = row["raw_deck_max_ns_audit_only"]
        if not np.isfinite(peak) or row["legacy_point_exceeded"] != (peak>.015):
            raise ValueError("inconsistent deck evidence")
        if peak>.015:
            pads = row.get("pad_guard_contacts_audit_only")
            key = row["phase"]+":"+("unknown" if pads is None else str(len(pads)))
            counts[key] = counts.get(key,0)+1
    if sum(counts.values())!=report["deck_comparison"]["legacy_exceedances"]:
        raise ValueError("incomplete deck evidence")
    return dict(result,exceedances_by_phase_and_pad_count=counts)


def audit(root, expected):
    digest,identity,report,ticks = read(root)
    if expected != digest:
        raise ValueError("unexpected source report")
    summary = dict(source=digest, case=identity[2],status=report["status"],reason=report.get("reason"),
                   physics_ticks=len(ticks))
    if "yogurt_trim" in report:
        summary["airborne"] = airborne_summary(report["yogurt_trim"])
    reference = report.get("vertical_reference_audit_only")
    hz = (reference or report.get("solver_diagnostic",{})).get("sim_hz")
    if hz and any("target_z_ns_audit_only" in t for t in ticks):
        lower = [t for t in ticks if "target_z_ns_audit_only" in t and t["phase"] != "release"]
        contact = next((i for i,t in enumerate(lower) if t["on_deck_support"]),len(lower))
        groups = dict(air=lower[:contact],contact=lower[contact:],
                      release=[t for t in ticks if t["phase"]=="release"])
        summary["vertical"] = {k:vertical_load(v,hz) for k,v in groups.items() if v}
        if reference:
            initial = reference["initial_vz"]
            for name, group in groups.items():
                if not group:
                    continue
                final = group[-1]["com_vz_m_s_audit_only"]
                total = reference["mass_kg"]*((final-initial)*hz/len(group)-reference["gravity_z"])
                item = summary["vertical"][name]
                item.update(required_non_gravity_n=total, unexplained_n=total-item["mean_total_n"])
                initial = final
    if "unload" not in report:
        return dict(summary, release=[], score=dict(status="release_not_started"))
    trial, = json.loads((root/"full_shelf_visual_readback.json").read_bytes())["trials"]
    summary["conditions"] = comparison_evidence(trial,report,ticks)
    if "deck_comparison" in report and summary["status"]=="full_shelf_release_verified":
        summary["status"] = "deck_comparison_finished"
    joints = {j.get("name"):j for j in et.parse(root/"fetch_basket_lift800.urdf").findall("joint")}
    names = trial["station"]["arm_joints"]
    start = heights(joints,names,report["descent"]["settled_state"])
    trace = report["unload"]["trace"]
    release = [t for t in ticks if t["phase"] == "release"]
    summary["pad_transitions"] = pad_transitions(release)
    summary["reported_support_by_pad_count"] = support_distribution(release)
    if not 0 <= len(release)-5*len(trace) <= 5:
        raise ValueError("expected five physics ticks per completed command")
    rows = []
    for i in range(0,len(release),5):
        group = release[i:i+5]
        k = i//5
        item = dict(command=k+1, tick=group[0]["tick"], count=len(group),
                    support=[t["on_deck_support"] for t in group],
                    held=[t["held"] for t in group],
                    peak_point_impulse_ns=[t.get("raw_deck_max_ns_audit_only") for t in group],
                    gap_m=[t.get("hull_gap_m_audit_only") for t in group])
        if k < len(trace):
            item["palm_right_left_um"] = ((heights(joints,names,trace[k])-start)*1e6).tolist()
        rows.append(item)
    score = full_shelf_release_score(ticks, placement_xy_bounds_m=report["unload"]["bounds"],
                                     **report["unload"].get("protocol",{}))
    calibration = reverse_preload(report) if identity[2]=="YogurtDrinkBottle" and report.get("preload_trace") else None
    return dict(summary, calibration=calibration, score=score, release=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("sha256")
    args = cli.parse_args()
    print(json.dumps(audit(args.root,args.sha256), allow_nan=False))
