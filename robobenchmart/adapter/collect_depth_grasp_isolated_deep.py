"""Record a validated deep-slot recovery without changing the locked job."""
import fcntl
import json
from pathlib import Path
import shutil
import signal
import sys

import numpy as np

import collect_depth_grasp_pilot as sim
from depth_grasp_contract import SCENE_ROOT, cohort, save_json


PROFILES = {
    17: ("MilkCoffeeCan", .076, .002),
    33: ("BerryEnergyCan", .032, .003),
}


def main(run, out, case):
    with (sim.ROOT / "data/after_contact_collection.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if shutil.disk_usage(sim.ROOT).free < 8 * 1024**3:
            raise RuntimeError("Less than 8 GiB free")
        root = Path(SCENE_ROOT)
        scene = json.loads((root / "manifest.json").read_text())
        locked = json.loads((run / "episodes/plan.json").read_text())
        if cohort(scene) != locked:
            raise ValueError("Scene differs from the locked 50 cases")
        sku, advance, offset = PROFILES[case]
        job = next(j for j in locked if j["id"] == case)
        if (job["sku"], job["level"], job["row"]) != (sku, 3, 3):
            raise ValueError("Unexpected case identity")
        donor_root = run / "episodes"
        donor = next(r for r in json.loads((donor_root / "progress.json").read_text())
                     if r["job"]["id"] == 44 and r["status"] == "accepted")
        with np.load(donor_root / donor["file"], allow_pickle=False) as rec:
            initial_arm = rec["state"][24, :7].copy()
        out.mkdir()
        save_json(out / "plan.json", [job])
        sim.initialize_sim()
        q, base, slot = sim.reconstruct_reference()
        base = base.copy()
        base[1, 3] += advance - .07
        signal.signal(signal.SIGALRM, sim.planning_timeout)
        if hasattr(sim.mplib, "set_global_seed"):
            sim.mplib.set_global_seed(20261114)
        with sim.extended_lift():
            env = sim.get_env(root / "scene")
            try:
                env.reset(seed=1, options={"reconfigure": True})
                b = env.unwrapped
                active = [j.name for j in b.agent.robot.get_active_joints()]
                q[0, [active.index(n) for n in sim.collect.arm_joint_names(b)]] = initial_arm
                row = dict(job=job, profile=0, planner_seed=20261114, initial_arm_source=44,
                           nominal_advance_total_m=advance, lateral_grasp_offset_m=offset,
                           close_ramp_steps=12)
                signal.alarm(120)
                try:
                    obs, target, shelf, slot, body, arrival = sim.prepare_guarded_slot(
                        env, job, (q, base, slot), scene, deep_standoff=True)
                    result = sim.demonstration(env, obs, target, shelf, slot, job, out,
                                               body_target=body, use_connected_insert=True,
                                               lateral_grasp_offset_m=offset, close_ramp_steps=12)
                    row.update(result, **arrival, status="accepted")
                except ValueError as err:
                    row.update(status="rejected", error=str(err))
                finally:
                    signal.alarm(0)
                save_json(out / "progress.json", [row])
                print(json.dumps(row), flush=True)
            finally:
                env.close()


if __name__ == "__main__":
    run, out, case = sys.argv[1:]
    main(Path(run).resolve(), Path(out).resolve(), int(case))
