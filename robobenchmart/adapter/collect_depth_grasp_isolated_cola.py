"""Record the audited Cola Zero case with its independently initialized planner."""
import fcntl
import json
from pathlib import Path
import shutil
import signal
import sys

import collect_depth_grasp_pilot as sim
from collect_depth_grasp_verified_rear import install
from depth_grasp_contract import SCENE_ROOT, cohort, save_json


def main(out):
    with (sim.ROOT / "data/after_contact_collection.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if shutil.disk_usage(sim.ROOT).free < 8 * 1024**3:
            raise RuntimeError("Less than 8 GiB free")
        out.mkdir()
        source = Path(SCENE_ROOT)
        manifest = json.loads((source / "manifest.json").read_text())
        job = next(j for j in cohort(manifest) if j["id"] == 47)
        if (job["sku"], job["level"], job["row"]) != ("ColaZeroCan", 2, 1):
            raise ValueError("Unexpected case identity")
        save_json(out / "plan.json", [job])
        sim.initialize_sim()
        install(sim)
        reference = sim.reconstruct_reference()
        signal.signal(signal.SIGALRM, sim.planning_timeout)
        if hasattr(sim.mplib, "set_global_seed"):
            sim.mplib.set_global_seed(20261114)
        with sim.extended_lift():
            env = sim.get_env(source / "scene")
            try:
                env.reset(seed=1, options={"reconfigure": True})
                signal.alarm(120)
                row = dict(job=job, profile=2, planner_seed=20261114)
                try:
                    result = sim.run_episode(env, job, reference, manifest, out,
                                             profile=2, use_connected_insert=True)
                    row.update(result, status="accepted")
                except ValueError as err:
                    row.update(status="rejected", error=str(err))
                finally:
                    signal.alarm(0)
                save_json(out / "progress.json", [row])
                print(json.dumps(row), flush=True)
            finally:
                env.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
