"""Compare wrist motion and inboard payload extent on completed physics ticks."""
import json
import sys

import numpy as np

sys.path.insert(0, "code.pYLPT2lE")
from lift_path import kinematics
from paired_holdout import data, root, sha


def measure(folder, fk, passed):
    trace = list(map(json.loads, (folder/"trace.jsonl").read_text().splitlines()))
    attached = next((r for r in trace if r["attached"]), None)
    if attached is None:
        assert not passed
        return None
    # Preparation and the 8 stationary dwell ticks are not policy steps.
    i = 86 + attached["step"] + 8
    with np.load(folder/"post_step.npz") as z, np.load(folder/"movie.npz") as movie:
        after = z["after"]
        clearance = movie["clearance"]
        held = movie["held"]
        action = movie["action"]
    assert len(after) == len(clearance) == len(held)
    assert len(action)-len(after) in ((0,) if passed else (0,1))
    assert held[i-14:i].all() and i >= 14
    assert clearance[i-1] == attached["clearance"]
    end = min(i+8, len(after))
    if end <= i:
        assert not passed
        return None
    np.testing.assert_allclose(action[i:end,:7],
        [r["limited"] for r in trace[attached["step"]:attached["step"]+end-i]],atol=1e-6,rtol=0)
    points = np.array([fk(q[:7])[0] for q in after[i-1:end]])
    travel = (points-points[0])*1000
    inward = (clearance[i-1]-clearance[i-1:end])*1000
    assert np.isfinite(travel).all() and np.isfinite(inward).all()
    k = int(np.argmax(inward))
    return dict(ticks=end-i, peak_mm=round(float(inward[k]),3),
                peak_tick=k, arm_x_mm=round(float(travel[k,0]),3),
                arm_z_mm=round(float(travel[k,2]),3),
                dwell_inward_mm=round(float((clearance[i-15]-clearance[i-1])*1000),3))


if __name__ == "__main__":
    batch = data/"fleet36_v01"
    assert sha(batch/"protocol.json") == "0fc7daeda6c9250fe2e7cb00902477e555c622eff9890b1958d4956ec1659e5e"
    protocol = json.loads((batch/"protocol.json").read_bytes())
    fk,_ = kinematics(root)
    for condition in protocol["conditions"]:
        counts = [0,0,0]
        for row in protocol["rows"]:
            folder = batch/condition/"lift8"/f"{row['id']:03}"
            if not (folder/"result.json").exists():
                continue
            result = json.loads((folder/"result.json").read_bytes())
            counts[0] += 1
            if not (folder/"trace.jsonl").exists():
                assert not result["passed"]
                continue
            assert json.loads((folder/"station.json").read_bytes())["job"] == row
            packet = measure(folder, fk, result["passed"])
            if packet:
                counts[1] += 1
                counts[2] += int(packet["peak_mm"] >= .5)
            if not result["passed"] or row["sku"]=="MilkCoffeeCan" or (packet and packet["peak_mm"]>=.5):
                print(condition, row["id"], row["sku"], result["passed"], packet)
        print(condition, "results, lift observations, inward >=0.5mm", counts)
