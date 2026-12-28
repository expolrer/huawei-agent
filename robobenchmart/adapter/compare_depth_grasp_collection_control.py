"""Regenerate the acquisition controller's motion on audited archived starts."""

import argparse
import json
from pathlib import Path
import signal

import numpy as np

import collect_depth_grasp_pilot as sim
from compare_depth_grasp_clean_dit import measured_errors
from depth_grasp_contract import save_json
from diagnose_depth_grasp_drift import install_trace
from diagnose_depth_grasp_matched import compare_commands, restore_collection_start
from train_depth_grasp_dit import preparation_exclusions
from train_depth_grasp_phase_bc import digest, read_cohort


def main(run, audit, output):
    data = run / "verified_pilot50/verified_episodes"
    training, validation = read_cohort(data)
    preparation_exclusions(data,audit,training)
    audit_rows = json.loads((audit / "summary.json").read_text())
    strict = {r["id"] for r in audit_rows if r["split"] == "validation" and r["matched_first_frame"]
              and not r["unscored_preparation_exceeds_guards"]}
    if len(strict) != 7 or not strict <= {r["job"]["id"] for r in validation}:
        raise ValueError("Expected all seven preparation-safe archived starts")
    recordings = {r["job"]["id"]:r for r in training+validation}
    scene_root = Path(sim.SCENE_ROOT)
    scene = json.loads((scene_root / "manifest.json").read_text())
    output.mkdir()
    save_json(output / "protocol.json", dict(protocol="canonical_collection_control_same_start_v1",
        audited_cohort_sha256=digest(data / "progress.json"), audit_sha256=digest(audit / "summary.json"),
        fixed_ids=sorted(strict), model_inference=False, action_replay=False, control_hz=20,
        uses_simulator_geometry=True, restoration_preparation_audited=True, demonstration_preparation_guarded=True))
    trace = install_trace()
    sim.initialize_sim()
    signal.signal(signal.SIGALRM,sim.planning_timeout)
    ref = sim.reconstruct_reference()
    rows = []
    with sim.extended_lift():
        env = sim.get_env(scene_root / "scene")
        try:
            for ident in sorted(strict):
                recording = recordings[ident]
                job = recording["job"]
                with np.load(data / recording["file"],allow_pickle=False) as source:
                    ep = {k:source[k] for k in ("state","action","phase","slot_in_arm","head_mask","head_depth_raw_mm")}
                starts = []
                trace.clear()
                if hasattr(sim.mplib,"set_global_seed"):
                    sim.mplib.set_global_seed(20261115+ident)
                with restore_collection_start(env,sim,ref,recording,data,recordings,ep,starts,base_hold=False):
                    actors = sim.prepare_exposed_slot(env,job,ref,scene)
                obs,actor,shelf,slot,body,_ = actors
                signal.alarm(100)
                try:
                    result = sim.demonstration(env,obs,actor,shelf,slot,job,None,body_target=body,
                                               guarded_sequence=True)
                except sim.Rejected as e:
                    result = dict(held_clear=False,steps=len(trace),error=str(e))
                finally:
                    signal.alarm(0)
                result.update(compare_commands(trace,ep),**measured_errors(trace,ep),id=ident,sku=job["sku"],
                              initial_check=starts[-1])
                save_json(output / f"{ident:03d}.json",dict(result=result,frames=trace))
                rows.append(result)
                save_json(output / "summary.json",rows)
                print("RESULT",json.dumps(result),flush=True)
        finally:
            env.close()
    save_json(output / "finished.json",dict(results=len(rows),held_clear=sum(r["held_clear"] for r in rows)))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","audit","output"):
        p.add_argument("--"+name,type=Path,required=True)
    main(**vars(p.parse_args()))
