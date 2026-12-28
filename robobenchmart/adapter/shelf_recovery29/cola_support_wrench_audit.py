"""Resolve contact moments of the archived held bottle; this never issues commands."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


FRONT_SUFFIX = "CocaColaPETProxy:0:1:0:0"
FINGERS = {"l_gripper_finger_link": "left_pad", "r_gripper_finger_link": "right_pad"}


def resolved_impulses(contacts, shelf_up):
    for pair in contacts:
        names = pair["body_order"]
        front = [i for i, name in enumerate(names) if name.endswith(FRONT_SUFFIX)]
        if len(front) != 1:
            continue
        index = front[0]
        sign = 1 if index == 0 else -1
        other = names[1 - index]
        for contact in pair["points"]:
            impulse = sign * np.array(contact["impulse_on_first_ns"])
            if np.linalg.norm(impulse) <= 1e-6:
                continue
            normal = sign * np.array(contact["normal_world"])
            separation = float(contact["separation_m"])
            upward = float(normal @ shelf_up)
            if "mixed_shelf" in other or "inactive_shelving" in other:
                if upward >= .8 and separation <= .003:
                    role = "near_upward_shelf"
                elif abs(upward) < .35:
                    role = "lateral_shelf"
                else:
                    role = "other_shelf"
            else:
                role = FINGERS.get(other, "other")
            yield role, np.array(contact["world_m"]), impulse, upward, separation, other


def summarize(rows, dt):
    categories = defaultdict(lambda: dict(force=np.zeros(3), moment=np.zeros(2), count=0,
                                           steps=0, gaps=[], axial_bands=[], entities=set()))
    for row in rows:
        shelf = np.array(row["shelf_world"])
        basis = shelf[:3, :3]
        body = shelf @ np.array(row["actors_shelf"]["front"])
        up = basis[:, 2]
        axis = body[:3, 2]
        righting = np.cross(axis, up)
        if np.linalg.norm(righting) < .1:
            raise ValueError("expected a held, non-upright bottle")
        righting /= np.linalg.norm(righting)
        # The same body origin is used for all roles; it is not claimed to be the center of mass.
        used = set()
        for role, point, impulse, _, gap, other in resolved_impulses(row["contacts"], up):
            t = categories[role]
            t["force"] += basis.T @ impulse
            relative = point - body[:3, 3]
            moment = np.cross(relative, impulse)
            t["moment"] += [moment @ righting, moment @ axis]
            t["count"] += 1
            t["gaps"].append(gap)
            t["axial_bands"].append(float(relative @ axis))
            t["entities"].add(other)
            used.add(role)
        for role in used:
            categories[role]["steps"] += 1
    duration = dt * len(rows)
    return {
        role: dict(points=row["count"], active_substeps=row["steps"],
                   mean_force_shelf_n=(row["force"] / duration).tolist(),
                   mean_moment_righting_and_axial_nm=(row["moment"] / duration).tolist(),
                   separation_range_m=[min(row["gaps"]), max(row["gaps"])],
                   axial_band_from_recorded_origin_m=[min(row["axial_bands"]), max(row["axial_bands"])],
                   counterpart_names=sorted(row["entities"]))
        for role, row in sorted(categories.items())
    }


def window(trace, first, last):
    rows = [r for r in trace["rows"] if first <= r["substep"] <= last]
    if [r["substep"] for r in rows] != list(range(first, last + 1)):
        raise ValueError("contact audit window is incomplete or duplicated")
    return rows


def audit(trace, report):
    if trace["audit_errors"] or trace["offline_truth_only"] is not True:
        raise ValueError("contact trace is not complete offline evidence")
    trial, = report["trials"]
    active = trial["active_view"]
    if trial["case"] != "cola" or trial["slot"] != [2, 1, 1] or not active["held_confirmed"]:
        raise ValueError("only the original witnessed front-bottle grasp is supported")
    end_close = 5 * (active["approach_commands"] + active["closure_commands"])
    baseline = window(trace, end_close - 39, end_close)
    pivot = active.get("cola_supported_pivot", {})
    completed = pivot.get("arm_commands", 0)
    result = dict(offline_audit_only=True, contact_mode="shelf_upward_vs_lateral",
                  held=summarize(baseline, .01), turn_substeps=0)
    if completed:
        end = end_close + 5 * completed
        rows = window(trace, end_close + 1, end)
        result.update(turn_substeps=len(rows), turn=summarize(rows, .01))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--report-sha256", required=True)
    p.add_argument("--trace-sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    def load(path, sha):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("unmatched contact archive checksum")
        return json.loads(raw)

    trace = load(a.archive / "activation_trace.json", a.trace_sha256)
    report = load(a.archive / "work/full_shelf_visual_readback.json", a.report_sha256)
    result = audit(trace, report)
    result.update(report_sha256=a.report_sha256, trace_sha256=a.trace_sha256)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
