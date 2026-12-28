"""Read-only audit of the full-shelf station reset and disturbance hold."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


def digest(data):
    return hashlib.sha256(data).hexdigest()


def audit(project, aligned, survey):
    profiles = json.loads((project / "recovery_v01/shelf_calibration.json").read_bytes())["profiles"]
    assert digest(json.dumps(profiles, sort_keys=True).encode()) == "ce1019d02d9ef6673860d379d6d4f1b9a57c739c3cac329e2bc4b3512099deda"
    raw = aligned.read_bytes()
    plan = json.loads(raw)
    assert digest(json.dumps(plan["poses"], sort_keys=True).encode()) == "ffb1bf27f5d92c915a87c62d4b2c0f1b94b75dce15d7b0bba4a87f6425df1f4f"
    packet = survey.read_bytes()
    evidence = json.loads(packet)
    assert evidence["aligned_stations_sha256"] == digest(raw)
    assert evidence["loaded_product_actors"] == 108 and evidence["row_gap3"]["counts"] == [36]*3
    trials = {t["case"]: t for t in evidence["trials"]}
    assert len(trials) == len(evidence["trials"]) == len(plan["poses"]) == 36
    assert {tuple(t["slot"]) for t in trials.values()} == {
        (level, col, 1) for level in range(2,5) for col in range(1,13)}
    for p in plan["poses"]:
        key = p["case"]
        t, old, new = trials[key], profiles[key], p["profile"]
        s, h = t["station"], t["hold"]
        assert t["slot"] == [p["level"], p["column"], 1]
        assert s["trace_sha256"] == old["trace_sha256"] == new["trace_sha256"]
        assert s["arm_reference_rad"] == new["measured_arm_rad"] == old["measured_arm_rad"]
        assert len(s["arm_reference_rad"]) == 7 and len(s["locked_joints"]) == 4
        assert s["lift_reference_m"] == new["lift_m"] and new["measured_jaw_m"] == old["measured_jaw_m"]
        assert p["physics_hold"]["passed"] and h["physics_steps"] == 160
        assert t["disturbance_source"] == "external_impulse" and t["samples"][-1]["tick"] == 100
        assert 0 <= h["station_joint_max_abs"] <= .00025 and 0 <= h["base_max_m"] <= .00025
        assert 0 <= h["base_max_deg"] <= .03 and 0 <= h["arm_tracking_max_rad"] <= .015
        e = s["max_readback_errors"]
        assert 0 <= e["joint_max_abs"] <= 1e-5 and 0 <= e["base_translation_m"] <= 1e-5
        assert 0 <= e["base_rotation_deg"] <= .002
        a,b = [r["base_world_quaternion_wxyz"] for r in (old,new)]
        cosine = abs(sum(x*y for x,y in zip(a,b))) / (math.hypot(*a)*math.hypot(*b))
        dx,dy,dz = [1000*(x-y) for x,y in zip(new["base_world_xyz"],old["base_world_xyz"])]
        yield dict(case=key,level=p["level"],column=p["column"],source=t["disturbance_source"],
                   base_dx_mm=dx,base_dy_mm=dy,base_dz_mm=dz,
                   base_angle_deg=math.degrees(2*math.acos(min(1,cosine))),
                   lift_delta_mm=1000*(new["lift_m"]-old["lift_m"]),
                   alignment_norm_mm=1000*math.dist(p["measured_reference_in_mount_m"],plan["desired_in_mount_m"]),
                   reset_base_mm=e["base_translation_m"]*1000,reset_deg=e["base_rotation_deg"],
                   reset_joint_bound=e["joint_max_abs"],hold_steps=h["physics_steps"],
                   hold_base_mm=h["base_max_m"]*1000,hold_deg=h["base_max_deg"],
                   hold_station_bound=h["station_joint_max_abs"],hold_arm_deg=math.degrees(h["arm_tracking_max_rad"]),
                   survey_sha256=digest(packet),trace_sha256=s["trace_sha256"])


if __name__ == "__main__":
    rows = list(audit(Path.cwd(),Path(sys.argv[1]),Path(sys.argv[2])))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
