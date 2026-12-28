"""Train only after all of the original 50 locked recordings pass validation."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

from assemble_depth_grasp_cohort import assemble
from depth_grasp_contract import save_json


RECORDINGS = (
    "episodes",
    "repair_missing_v02/closer_standoff",
    "repair_missing_v02/connected_insert",
    "repair_verified_rear_v01/verified_rear",
    "repair_verified_rear_v01/verified_rear_connected",
    "repair_isolated_cola_v01/episodes",
    "repair_isolated_berry_v01/episodes",
)


def main(run, milk, gpu):
    work = run / "verified_pilot50"
    lock_path = run.parent / "after_contact_collection.lock"
    with lock_path.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert milk.resolve().is_relative_to(run)
        pids = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True).strip()
        if pids:
            raise RuntimeError(f"Requested GPU is occupied: {pids}")
        work.mkdir()
        data = work / "verified_episodes"
        model = work / "model"
        status = work / "status.json"

        def mark(phase, **info):
            payload = dict(phase=phase, pid=os.getpid(), **info)
            save_json(status, payload)
            print(payload, flush=True)

        try:
            mark("verifying_cohort")
            assemble(run / "episodes/plan.json", [*(run / p for p in RECORDINGS), milk],
                     data, hardlink=True)
            mark("training", accepted=50, data=str(data))
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
                       OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
            ckpt = model / "latest.pt"
            trainer = Path(__file__).with_name("train_depth_grasp_dit.py")
            subprocess.run([sys.executable, "-u", "-B", str(trainer), "--data", str(data),
                            "--output", str(model), "--epochs", "1"], env=env, check=True)
            if not ckpt.is_file():
                raise RuntimeError("No checkpoint saved by trainer")
            mark("training_finished", accepted=50, checkpoint=str(ckpt))
        except Exception as error:
            mark("needs_review", error=str(error))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--milk", required=True, type=Path)
    parser.add_argument("--gpu", required=True, type=int)
    args = parser.parse_args()
    main(args.run.resolve(strict=True), args.milk.resolve(strict=True), args.gpu)
