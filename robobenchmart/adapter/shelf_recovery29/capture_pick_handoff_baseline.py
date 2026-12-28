"""Extract verified, phase-matched traditional-pick references from the 32 archive."""

import hashlib
import json
import math
from pathlib import Path

from calibrate_archive import base, verified


INDEX_SHA = "8833cc7e2531a22a03b2bfec9808351e0b241df612adfd08a8ea9fd7969a8ca2"
CASES = ("cola", "CherrySodaCan")
COLA_SUPPLEMENT = base / "supplement/cola/eval/cola/vision/trial_51"


def rotate_inverse(wxyz, v):
    w, x, y, z = wxyz
    u = (-x, -y, -z)
    cross = lambda a, b: (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    t = tuple(2 * n for n in cross(u, v))
    return [original + w * p + c for original, p, c in zip(v, t, cross(u, t))]


def measure(row):
    if (row["contacts"] or not row["completed_guard_step"] or row["phase"] != 0
            or row["event"]["held"] or row["event"]["target_neighbor_contact"]):
        raise ValueError("invalid stage before the original grasp")
    displacement = [x - y for x, y in zip(row["target_xyz"], row["measured_tcp_xyz"])]
    return dict(step=row["step"], arm_rad=row["measured_arm"], finger_joint_m=row["measured_gripper"],
                tcp_world_m=row["measured_tcp_xyz"], tcp_world_quat_wxyz=row["measured_tcp_quat"],
                target_world_m=row["target_xyz"],
                target_origin_in_tcp_m=rotate_inverse(row["measured_tcp_quat"], displacement),
                base_world_m=row["base_xyz"], base_world_quat_wxyz=row["base_quat"], lift_m=row["lift_m"])


def read_evidence(path, digest):
    if path.resolve(strict=True).parent == COLA_SUPPLEMENT and path.name in ("result.json", "trace.json"):
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError("cola supplement digest does not match the reviewed index")
        return json.loads(blob)
    return verified(path, digest)


def extract(trial):
    path = Path(trial["result"])
    data = read_evidence(path, trial["result_sha256"])
    pick, = data["picks"]
    if not data["front_stop_only"] or not pick["held_clear"] or not pick["visual"]["close_issued"]:
        raise ValueError("reference is not a successful traditional front-stop grasp")
    trace = read_evidence(path.parent / pick["trace_file"], trial["trace_sha256"])
    close = next(i for i, row in enumerate(trace) if row["phase"] == 1 and row["command_gripper"] < 0)
    if close <= 0 or any(row["phase"] != 0 for row in trace[:close]):
        raise ValueError("no comparable open-jaw phase preceding closure")
    ready, preclose = measure(trace[0]), measure(trace[close - 1])
    if not all(math.isfinite(n) for row in (ready, preclose)
               for value in row.values() for n in (value if isinstance(value, list) else [value])):
        raise ValueError("nonfinite archive reference")
    return dict(trial=trial["trial"], offset_m=trial["offset_m"], result=str(path),
                result_sha256=trial["result_sha256"], trace_sha256=trial["trace_sha256"],
                standby=ready, last_open_before_closure=preclose,
                planned_approach_tilt_rad=pick["visual"]["tilt"])


def main():
    index = base / "all36.json"
    raw = index.read_bytes()
    if hashlib.sha256(raw).hexdigest() != INDEX_SHA:
        raise ValueError("unexpected source campaign")
    entries = json.loads(raw)["episodes"]
    cases = {}
    for case in CASES:
        samples = [extract(x) for x in entries if x["case"] == case]
        nominal = min(samples, key=lambda x: (abs(x["offset_m"]), x["trial"]))
        cases[case] = dict(nominal_standby=nominal, verified_success_samples=len(samples),
                           observed_offsets_m=[min(x["offset_m"] for x in samples),
                                               max(x["offset_m"] for x in samples)], samples=samples)
    print(json.dumps(dict(source=str(index), source_sha256=INDEX_SHA, cases=cases,
        caveats=["Success references are archived traditional-vision tests of the original fixture.",
                 "Item yaw and independent post-release standing are not in these source traces.",
                 "Observed ranges are not a claim of recovery generalization."]), allow_nan=False))


if __name__ == "__main__":
    main()
