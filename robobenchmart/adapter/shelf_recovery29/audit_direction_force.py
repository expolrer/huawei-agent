"""Compare measured clamp balance over matched short wrist displacement."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def checked_json(raw, expected):
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("raw simulation report does not match its SHA256")
    return json.loads(raw)


def readout(doc, station, *, phase_name):
    trial, = doc["trials"]
    if (doc["aligned_stations_sha256"] != station or trial["case"] != "YogurtDrinkBottle"
            or trial["slot"] != [4, 12, 1] or trial["impulse"] != "yogurt_side_impulse_1.00"):
        raise ValueError("force report does not identify the reviewed bottle and original station")
    pivot = trial["active_view"]["physical"]["cola_supported_pivot"]
    phase, expected_delta = {
        "aisle": ("first_aisle_relocation", [0., .002, 0.]),
        "third": ("reviewed_third_stage", [.003, 0., 0.]),
        "inboard": (None, [.0012, 0., 0.]),
    }[phase_name]
    phase = pivot if phase is None else pivot[phase]
    if phase_name == "third":
        phase = phase["physical"]
    if phase["release_commands"] or not phase["last_support_substep"]["touching_deck"]:
        raise ValueError("force comparison requires a supported pulse with no release")
    tracking = phase["wrist_tracking"]
    target = np.asarray(tracking["goal_m"])
    if not np.allclose(abs(target), expected_delta) or (phase_name == "aisle" and target[1] >= 0.):
        raise ValueError("unexpected wrist translation direction or length")
    samples = tracking["samples"]
    forces = phase["force_samples"]
    if len(forces) not in (len(samples), len(samples) + 1) or len(samples) < 2:
        raise ValueError("cannot align each TCP read to its same-command force read")
    parsed = []
    for sample, force in zip(samples, forces):
        left, right = (float(force[name]["force_n"]) for name in ("left", "right"))
        along = float(sample["along_m"])
        if not np.isfinite([left, right, along]).all() or not (.5 <= left <= 1.5 and .5 <= right <= 1.5):
            raise ValueError("aligned samples must be inside the common force window")
        parsed.append((along, left, right))
    return np.asarray(parsed), forces[-1] if len(forces) != len(samples) else None


def matched_summary(path, distance):
    near = int(np.argmin(abs(path[:, 0] - distance)))
    a, b = path[0], path[near]
    if abs(b[0] - distance) > .00002 or near == 0:
        raise ValueError("archived translations do not cover a common displacement")
    return dict(command=near + 1, along_mm=float(1000. * b[0]), left_n=float(b[1]), right_n=float(b[2]),
                left_change_n=float(b[1] - a[1]), right_change_n=float(b[2] - a[2]),
                total_change_n=float(b[1:].sum() - a[1:].sum()),
                first_readout_n=a[1:].tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--straight-sha256", required=True)
    p.add_argument("--inboard-sha256", required=True)
    p.add_argument("--straight-station", required=True)
    p.add_argument("--inboard-station", required=True)
    p.add_argument("--inboard", type=Path, required=True)
    a = p.parse_args()
    same_trial = checked_json(sys.stdin.buffer.read(), a.straight_sha256)
    direct, stopped = readout(same_trial, a.straight_station, phase_name="aisle")
    third, _ = readout(same_trial, a.straight_station, phase_name="third")
    inboard, _ = readout(checked_json(a.inboard.read_bytes(), a.inboard_sha256), a.inboard_station, phase_name="inboard")
    distance = min(.000155, direct[:, 0].max(), inboard[:, 0].max(), third[:, 0].max())
    summary = dict(status="matched_force_direction_audit", matched_tcp_mm=1000 * distance,
                   straight_aisle=matched_summary(direct, distance), lateral_inboard=matched_summary(inboard, distance),
                   preceding_inboard_same_trial=matched_summary(third, distance),
                   unpaired_guard_stop=stopped, source_sha256=[a.straight_sha256, a.inboard_sha256],
                   diagnostic_only=True)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
