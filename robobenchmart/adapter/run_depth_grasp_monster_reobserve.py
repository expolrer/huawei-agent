"""Retry Monster at fixed step 54 with a separately logged second-row observation move."""
import argparse
from pathlib import Path

import numpy as np

from depth_grasp_contract import save_json
from depth_grasp_successor_reobserve import successor_home
from queue_depth_grasp_endpoint_probe import BASE, ROOT, read, sha
from run_depth_grasp_sealed_window import PILOT, PROTOCOL_SHA, run as fixed_run


SKU = "MonsterEnergyDrink"


def derive():
    path = PILOT / "protocol.json"
    if sha(path.read_bytes()) != PROTOCOL_SHA:
        raise ValueError("Changed original fixed-window plan")
    plan = read(path)["source"]
    candidate, = [r for r in plan["rows"] if r["sku"] == SKU and r["prefix_steps"] == 54]
    case = ROOT / "dit_sealed10_replay_v01" / SKU
    trial, = case.glob("level_*_column_*")
    lane = read(trial / "lane.json")
    first, second = lane["rows"]
    if (not first["held_clear"] or not first.get("recovery_handoff") or first["actor"] != candidate["actor"]
            or second["held_clear"] or second["error"] != "initial head target mask is empty"):
        raise ValueError("Expected the exact observed second-row capture rejection")
    first_frame = read(trial / first["trace"])["preparation"]
    if first_frame[:54] != candidate["expected_frames"]:
        raise ValueError("Fixed first-row prefix was not physically reproduced")
    training = BASE / "training_manifest.json"
    if sha(training.read_bytes()) != plan["manifest_sha256"]:
        raise ValueError("Changed first-row correction training manifest")
    record, = [r for r in read(training)["examples"] if r["job"]["actor"] == second["actor"]]
    episode = Path(record["file"]).resolve(strict=True)
    if not episode.is_relative_to(BASE / "collection") or sha(episode.read_bytes()) != record["sha256"]:
        raise ValueError("Changed verified second-row camera recording")
    with np.load(episode, allow_pickle=False) as raw:
        pixels = int(np.count_nonzero(raw["head_mask"][0]))
        if not pixels:
            raise ValueError("Archived arrival pose did not observe the target")
        state = raw["state"][0].tolist()
    m = dict(actor=second["actor"], state=state, source_episode_sha256=record["sha256"])
    receipt = dict(protocol="monster_second_row_reobserve_diagnostic_v1", sku=SKU, fixed_prefix=54,
                   preserved_failure=str(trial / "acceptance.json"), failure_row=2,
                   archived_observation_pixels=pixels, successor_reacquire=m,
                   no_training=True, not_a_fixed_window_replacement=True)
    return candidate, receipt


def run(output):
    import capture_depth_grasp_recovery as pipeline

    candidate, evidence = derive()
    capture = pipeline.capture

    def diagnostic(make_env, lanes, ref, scene, tucked, out, selected, seed):
        fixed, = selected
        if fixed != candidate:
            raise ValueError("Fixed original window changed before re-observation diagnostic")
        altered = dict(fixed, successor_reacquire=evidence["successor_reacquire"])
        lane, = [lane for lane in lanes if lane[0]["actor"] == fixed["actor"]]
        successor_home(altered, lane)
        save_json(out / "reobservation_scope.json", evidence)
        return capture(make_env, lanes, ref, scene, tucked, out, [altered], seed)

    pipeline.capture = diagnostic
    try:
        fixed_run(SKU, output)
    finally:
        pipeline.capture = capture


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=lambda value: Path(value).resolve())
    a = p.parse_args()
    if a.output is None:
        print(derive()[1])
    else:
        run(a.output)
