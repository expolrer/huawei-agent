"""Bind all five predeclared external falls to their archived sensor frames."""
import hashlib
import json
from pathlib import Path
import sys

from audit_multi_pose import CAN_BUNDLE, FIXTURES, checked, sources
from audit_shape_falls import inspect_trial

PACKETS = (
    "996324fc839bd89cc1d0746331b39292f52f64ce4b455c5afd80e22ae7f46808",
    "fd1fcd2804cf3d6c3bae42f4bcd2f87559f3f20eb7cc5c2ee3ec9211967c5737",
    "0601e52af5d772f88c0e59922608be1659bb0565cf0fbbee494648e4aac544ac",
    "4f3cf68e247f0153e1e55e9be0b511baa53b6ae3153eca0c370d5ba5dc02df1e",
    "2a58e5e5ffa3eacad639a4227150b54d9a557ea931ed675c78f858e7843c8a74",
)
FRAMES_SHA = (
    "31504a586b598fe9790db5d9547a3ac18f10a5866116c4a00829770618654356",
    "bdbc486b980c350b9e63f2ccfa064ace42f18910c68a69c3c496e5eb8c1746f7",
    "0322721706d01f6bc103ee1d3fa477753da694aa5c7e1a1fe712f0462fbf3fbd",
    "836485b2dab7f366e3161f9bdfcea30e2bc3475f04366fca1b1cb629bd19aea9",
    "312e4b4f98cad1b9870114ab9ae2874c0679947638a75443e6fd945106dd451c",
)


def reference(job, i):
    if type(i) is not int or not 0 <= i < len(FIXTURES):
        raise ValueError("fixture index")
    sources(job, CAN_BUNDLE)
    vision = job / f"fixture_{i}" / "vision"
    packet = json.loads(checked(vision / "full_shelf_visual_readback.json", PACKETS[i]))
    t, = [r for r in packet["trials"] if r["case"] == "BlackCoffeeCan"]
    folder = vision / "BlackCoffeeCan_tip"
    dx, sign, inward = FIXTURES[i]
    fixture = t["fixture_audit_only"]
    impulse, = t["imposed_disturbance"]
    x, y, z = impulse["impulse_shelf_ns"]
    if (fixture["index"] != i or fixture["dx_m"] != dx*.001 or x*sign <= 0
            or abs(y/abs(x)-inward) > 1e-9 or z or inspect_trial(t, vision) != "clear"):
        raise ValueError("not a clear fixed external disturbance")
    digest = hashlib.sha256()
    for p in sorted(folder.glob("*.npz")):
        digest.update(p.name.encode()+hashlib.sha256(p.read_bytes()).digest())
    if digest.hexdigest() != FRAMES_SHA[i]:
        raise ValueError("sensor mismatch")
    # Keep posthoc object transforms outside the visual estimator.
    return folder, {k:t[k] for k in ("case","station","shelf_from_world",
                                     "nominal_box_shelf_m","search_box_shelf_m")}


if __name__ == "__main__":
    job = Path(__file__).resolve().parent.parent / "canPoses29.mjScBIzb"
    if sys.argv[1:] == ["--check"]:
        for i in range(5):
            folder, t = reference(job, i)
            try:
                checked(folder.parent/"full_shelf_visual_readback.json", PACKETS[(i+1)%5])
            except ValueError:
                print(i, t["station"]["trace_sha256"], "wrong fixture rejected")
            else:
                raise ValueError("misbinding")
        sys.exit()
    if sys.argv[1:] != ["--run"]:
        raise ValueError("expected --check or --run")
    from can_visual_closure import predict
    with open("coffee.jsonl", "x") as f:
        for i in range(5):
            folder, t = reference(job, i)
            routes = predict(folder, job.parents[2]/"shelf_recovery_assets_v01", t["case"],
                             t["station"], t["shelf_from_world"], t["nominal_box_shelf_m"],
                             t["search_box_shelf_m"])
            print(json.dumps(dict(index=i, frames=FRAMES_SHA[i], routes=routes, arm_commands=0),
                             allow_nan=False), file=f, flush=True)
