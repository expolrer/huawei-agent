"""Execute one authorized corrective window from a verified prior pilot protocol."""
import argparse
from pathlib import Path

from queue_depth_grasp_endpoint_probe import BASE, ROOT, RUN, check_volume, read, sha


PILOT = (ROOT / "departure_refit_v02_pose_sources_fix1"
         / "depth_grasp_pilot50_departure_before_refit_v02/pilot_first_window")
PROTOCOL_SHA = "8dcc4de3922d50e64a12230e986075af9097bb21a64b97f0b8d1e6b028644e60"
CASES = {
    "TonicWaterCan": 150, "CherrySodaCan": 132, "MonsterEnergyDrink": 54,
    "GreenTeaPET": 60, "AppleJuicePET": 96, "WheatBeerCan": 78,
    "PearCiderBottle": 66, "PlumWineBottle": 36, "KombuchaBottle": 60, "SportsDrinkPET": 30,
}
SOURCE = ROOT / "depth_grasp_pilot50_third_retirement_frozen_refit_v01"


def run(sku, output):
    import align_depth_grasp_opening as alignment
    import capture_depth_grasp_recovery as pipeline

    proof_path = PILOT / "protocol.json"
    if sha(proof_path.read_bytes()) != PROTOCOL_SHA:
        raise ValueError("Pilot plan identity changed")
    proof = read(proof_path)
    receipt = read(PILOT / "finished.json")
    if receipt["attempted"] != 1 or receipt["verified"] != 1 or not receipt["no_fit_started"]:
        raise ValueError("Pilot is not a verified, capture-only reference")
    roster = {row["sku"]: row["prefix_steps"] for row in proof["source"]["rows"]
              if row["status"] == "requires_physical_recheck"}
    if roster != dict(CASES, PepsiPETProxy=138) or sku not in CASES:
        raise ValueError("Unexpected fixed-window roster")
    check_volume(output.parent)
    capture = pipeline.capture

    def only_target(make_env, lanes, ref, scene, tucked, out, candidates, seed):
        if out != output or read(out / "protocol.json")["source"] != proof["source"]:
            raise ValueError("Rebuilt protocol differs from the sealed pilot")
        target, = [r for r in candidates if r["sku"] == sku]
        if target["prefix_steps"] != CASES[sku]:
            raise ValueError("Fixed window moved")
        print(f"CAPTURE_ONLY sku={sku} prefix={CASES[sku]} output={out}", flush=True)
        return capture(make_env, lanes, ref, scene, tucked, out, [target], seed)

    pipeline.capture = only_target
    try:
        alignment.main(RUN, BASE, output, pose_comparison=SOURCE / "comparison",
                       pose_fit=SOURCE / "fit", pose_departure_side="before", pose_tool_fallback=True)
    finally:
        pipeline.capture = capture
    finished = read(output / "finished.json")
    row, = read(output / "summary.json")
    if (finished["attempted"] != 1 or row["sku"] != sku or finished["promoted"]
            or not finished["no_fit_started"] or finished["verified"] != int(row["accepted"])):
        raise ValueError("Invalid capture-only result")
    print(f"RESULT sku={sku} verified={finished['verified']} reason={row.get('rejection')}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sku", choices=CASES, required=True)
    p.add_argument("--output", required=True, type=lambda value: Path(value).resolve())
    run(**vars(p.parse_args()))
