"""Run the corrected sampler on the fixed trajectory-diagnosis cases."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

import collect_depth_grasp_pilot as sim
from depth_grasp_contract import save_json
from depth_grasp_sampler import BOUNDED_DDIM
from diagnose_depth_grasp_drift import install_trace, setup_profile
from evaluate_depth_grasp_dit import Policy, rollout
from launch_depth_grasp_eval import check_cohort


def main(run, output, hold_probe=False):
    # This is a separate simulator on GPU0. It reads the same frozen inputs,
    # but never writes into the main evaluation's output or dataset.
    with (output.parent / "replay_gpu0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
            raise ValueError("Use the isolated GPU0 for this diagnostic")
        busy = subprocess.check_output(("nvidia-smi", "-i", "0", "--query-compute-apps=pid",
                                        "--format=csv,noheader"), text=True).strip()
        if busy:
            raise RuntimeError(f"Diagnostic GPU0 busy: {busy}")
        evals = run / "evaluations"
        baseline_dir = evals / "drift_diagnostics_base_hold_v01/data"
        baseline = {(r["level"], r["group"]): r for r in json.loads((baseline_dir / "summary.json").read_text())
                    if r["mode"] == "epoch15"}
        data = run / "verified_pilot50/verified_episodes"
        accepted = {r["job"]["actor"]: r for r in json.loads((data / "progress.json").read_text())}
        pair = json.loads((evals / "compare_epoch15_epoch125_three_layers_v01/comparison_plan.json").read_text())
        path = run / "continuation125_v01/model/best_val.pt"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != pair["checkpoint_hashes"]["epoch15"]:
            raise ValueError("Different checkpoint from baseline")
        check_cohort(run, data, torch.load(path, map_location="cpu", weights_only=True))
        scene_dir = Path(sim.SCENE_ROOT)
        scene = json.loads((scene_dir / "manifest.json").read_text())
        output.mkdir()
        cases = [j for j in pair["cases"] if not hold_probe or j["level"] in (3, 4)]
        save_json(output / "protocol.json", dict(protocol=("bounded_ddim_oracle_hold_probe_v1" if hold_probe
                  else "bounded_ddim_trajectory_diagnostic_v1"), assisted_oracle_hold=hold_probe,
                  sampler=BOUNDED_DDIM, weights_sha256=digest, control=pair["control"], cases=cases))
        trace = install_trace()
        sim.initialize_sim()
        ref = sim.reconstruct_reference()
        policy = Policy(path, "cuda", bounded_ddim=True)
        control = dict(pair["control"], control_hz=20)
        if hold_probe:
            control["diagnostic_hold_after_grasp"] = True
        rows = []
        with sim.extended_lift():
            env = sim.get_env(scene_dir / "scene")
            try:
                for nominal in cases:
                    rec = accepted[nominal["actor"]]
                    source = Path(rec["source"])
                    attempts = json.loads((source.parent / f"attempts_{rec['job']['id']:03d}.json").read_text())
                    profile, = (a["profile"] for a in attempts if a["status"] == "accepted")
                    matched = dict(rec["job"], rollout_seed=nominal["rollout_seed"])
                    for group, job, pick in (("matched", matched, profile), ("nominal", nominal, 0)):
                        trace.clear()
                        with setup_profile(pick, base_hold=True):
                            result = rollout(sim, env, policy, job, ref, scene, control)
                        old = baseline[(job["level"], group)]
                        if (not np.allclose(old["realized_base_in_shelf"], result["realized_base_in_shelf"], rtol=0, atol=1e-6)
                                or abs(old["realized_initial_lift_m"] - result["realized_initial_lift_m"]) > 1e-6):
                            raise ValueError("Corrected sampler started in a different pose")
                        result["group"] = group
                        result["physical_hold_steps"] = sum(bool(f["event"] and f["event"]["held"]) for f in trace)
                        if group == "matched":
                            with np.load(data / rec["file"], allow_pickle=False) as ep:
                                count = min(60, len(trace), len(ep["action"]))
                                command = np.asarray([f["command_arm"] for f in trace[:count]])
                                result["first60_arm_mae_rad"] = float(np.mean(np.abs(command - ep["action"][:count, :7])))
                        save_json(output / f"{job['level']}_{group}.json", dict(result=result, frames=trace))
                        rows.append(result)
                        save_json(output / "summary.json", rows)
                        print(json.dumps(result), flush=True)
            finally:
                env.close()
        save_json(output / "finished.json", dict(cases=len(rows)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--hold-probe", action="store_true")
    a = p.parse_args()
    main(a.run.resolve(strict=True), a.output.resolve(), a.hold_probe)
