"""Compare the full synthetic-rest return, without authorizing release."""
import hashlib
import json
from pathlib import Path
import sys

from inspect_rest_hover import trace_delta


BASELINES = {
    "SakeBottle": ("hoverStereoAudit29.G4WiBvCa", "8960eb9b5817616d267c2de55b976a3e8c341a9b02dd42635acc7149a3d028b8"),
    "AmberLagerBottle": ("hoverStereoAudit29.EsARDwnZ", "6798743ea2160aa04cc0c11541074020288a89e241ce78c03922389ea5753f7b"),
    "PearCiderBottle": ("aisleStereo29.sZLMITEL", "99acc603ad12e4ccaa9054f669258ce9e099725ac040a8f777f3a62082d58892"),
}


def read(job):
    path = job/"vision/full_shelf_visual_readback.json"
    raw = path.read_bytes()
    doc = json.loads(raw)
    t, = doc["trials"]
    v = t["active_view"]
    event, = t["imposed_disturbance"]
    if (doc["loaded_product_actors"] != 108 or doc["row_gap3"]["counts"] != [36]*3
            or doc["aligned_stations_sha256"] != "4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9"
            or t["disturbance_source"] != "centered_rest_fixture"
            or v["fixture"] != "synthetic_rest" or event.get("fixture") != "centered_rest_only"
            or event.get("motion_authorized") is not False or "impulse_shelf_ns" in event):
        raise ValueError("wrong scene or disturbance")
    if v["load_cap_n"] != 50 or v["return_preview"]["stage"] != "hover":
        raise ValueError("missing guarded return")
    for r in v["return_trace"]:
        for side in ("left", "right"):
            if not .35 <= r[side]["force_n"] <= 50:
                raise ValueError("return force outside bounds")
    return t, hashlib.sha256(raw).hexdigest()


def compare(job):
    live, sha = read(job)
    name, expected = BASELINES[live["case"]]
    baseline = job.parent/name
    prior, digest = read(baseline)
    if digest != expected or job.samefile(baseline) or sha == digest:
        raise ValueError("invalid baseline or duplicate")
    for k in ("case","slot","station","nominal_box_shelf_m","shelf_from_world","imposed_disturbance"):
        if prior[k] != live[k]:
            raise ValueError("initial condition changed: "+k)
    a, b = prior["active_view"], live["active_view"]
    for k in ("contact_plan_sha","rest_encoder_pilot_sha","rest_carry_sha","return_sha",
              "trajectory_sha256","sweep_sha256"):
        if not a[k] or a[k] != b[k]:
            raise ValueError("plan changed: "+k)
    delta = trace_delta(a["return_trace"], b["return_trace"])
    return dict(case=live["case"], source=live["disturbance_source"], status=b["status"],
                baseline_sha=digest, run_sha=sha, delta=delta, motion_authorized=False,
                identical_trace=all(delta[k]==0 for k in ("max_command_rad","max_encoder_rad","max_force_n")))


if __name__=="__main__":
    print(json.dumps(compare(Path(sys.argv[1])),allow_nan=False))
