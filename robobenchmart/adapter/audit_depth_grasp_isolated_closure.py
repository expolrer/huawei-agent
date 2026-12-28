"""Read-only audit of first-close timing in isolated, replay-verified fixed windows."""
import json
from pathlib import Path

import numpy as np

from depth_grasp_corrective_view import check_handoff_record
from depth_grasp_target_anchor import digest, load
from queue_depth_grasp_endpoint_probe import ROOT
from run_depth_grasp_sealed_window import CASES, PILOT, PROTOCOL_SHA


def inspect_case(root, row, fixed):
    n = fixed["prefix_steps"]
    result, = load(root / "summary.json")
    receipt = load(root / "finished.json")
    manifest = root / "verified_corrective_examples.json"
    if result["actor"] != fixed["actor"] or not receipt["no_fit_started"] or receipt["promoted"]:
        raise ValueError("Unexpected actor or fit state")
    if receipt["training_view_sha256"] != digest(manifest):
        raise ValueError("Changed candidate data manifest")
    if not result["accepted"]:
        if receipt["verified"] or load(manifest)["examples"]:
            raise ValueError("Rejected case exposes trainable episodes")
        return dict(sku=fixed["sku"], prefix=n, passed=False, reason=result["rejection"])

    trial, = root.glob("level_*_column_*")
    if (not row["accepted"] or result != load(trial / "acceptance.json")
            or receipt["verified"] != 1 or load(manifest)["examples"] != result["recordings"]
            or result["replay"]["verified_recovery_transition_steps"] != n):
        raise ValueError("Independent replay result disagrees with the fixed roster")
    captured = load(trial / "lane.json")["rows"][0]
    trace = load(trial / captured["trace"])
    path = Path(result["recordings"][0]["file"]).resolve(strict=True)
    original = (trial / "episodes" / captured["recording"]["file"]).resolve(strict=True)
    handoff = result["replay"]["verified_recovery_handoff"]
    prefix = handoff["brake_ticks"] + handoff["settle_ticks"]
    if not path.is_relative_to(trial / "episodes") or not original.is_relative_to(trial / "episodes"):
        raise ValueError("An accepted episode left its dedicated directory")
    if (digest(path) != result["recordings"][0]["sha256"]
            or digest(original) != result["replayed_rows"][0]["sha256"]):
        raise ValueError("First-row replay recording identity changed")
    check_handoff_record(path, original, prefix, preparation=trace["preparation"],
                         policy=fixed["expected_frames"])
    steps = trace["steps"]
    with np.load(original, allow_pickle=False) as data:
        t = int(np.flatnonzero(data["action"][:, 7] < -.5)[0])
        if (t < 1 or t + 1 >= len(steps) or steps[t]["phase"] != 1
                or not steps[t]["completed_guard_step"] or steps[t]["contacts"]
                or steps[t-1]["event"]["held"] or steps[t-1]["event"]["target_neighbor_contact"]
                or abs(float(data["state"][t, 7]) - steps[t-1]["measured_gripper"]) > 1e-7
                or abs(float(data["state"][t+1, 7]) - steps[t]["measured_gripper"]) > 1e-7):
            raise ValueError("The first-close label is not bound to a real pre-action observation")
        before = float(data["state"][t, 7])
        after = float(data["state"][t+1, 7])
        head = int(np.count_nonzero(data["head_mask"][t]))
    return dict(sku=fixed["sku"], prefix=n, passed=True, brake_and_settle_frames=prefix,
                expert_first_strong_close_frame=t, joined_first_strong_close_frame=t+prefix,
                preclose_single_finger_mm=1000*before, postclose_single_finger_mm=1000*after,
                preclose_head_pixels=head, held_after_first_close=steps[t]["event"]["held"],
                accepted_record_sha256=result["recordings"][0]["sha256"])


def run():
    protocol = PILOT / "protocol.json"
    if digest(protocol) != PROTOCOL_SHA:
        raise ValueError("Changed sealed reference plan")
    rows = {v["sku"]: v for v in load(protocol)["source"]["rows"] if v["sku"] in CASES}
    if {s: x["prefix_steps"] for s, x in rows.items()} != CASES:
        raise ValueError("Different fixed roster")
    done = []
    for name in ("dit_sealed10_replay_v01", "dit_sealed10_replay_cont_v01", "dit_sealed10_replay_tail_v01"):
        run_dir = ROOT / name
        s = load(run_dir / "status.json")
        for row in s["results"]:
            sku = row["sku"]
            if row["return_code"]:
                done.append(dict(sku=sku, prefix=CASES[sku], passed=False, infrastructure_error=row["return_code"]))
            else:
                done.append(inspect_case(run_dir / sku, row, rows[sku]))
    order = [a["sku"] for a in done]
    if order != list(CASES)[:len(done)]:
        raise ValueError("Fixed cases were duplicated or reordered")
    return dict(protocol="isolated_fixed_window_causal_closure_audit_v1", fixed_roster=list(CASES),
                commands_sent=0, no_training=True, rows=done)


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, allow_nan=False))
