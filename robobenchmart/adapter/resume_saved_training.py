"""Resume both experiment variants from verified, immutable pause checkpoints."""
import argparse
from datetime import datetime
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import dill
from omegaconf import OmegaConf
import torch


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_status(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pause_directory", type=Path)
    parser.add_argument("--train-only", action="store_true",
                        help="Do not start evaluation when training completes")
    parser.add_argument("--mask-audit", type=Path,
                        help="Require a passed all-frame training-mask audit")
    parser.add_argument("--no-milestone-copies", action="store_true",
                        help="Keep latest/best/final weights without extra milestone copies")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    dex = Path(os.environ.get("DEXGRASPVLA_ROOT", str(Path.home() / "robot/dexgraspvla")))
    manifest_path = args.pause_directory.resolve() / "pause_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    lock = (root / "data/after_contact_collection.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    processes = subprocess.check_output(["ps", "-eo", "args="], text=True)
    for command in processes.splitlines():
        if "fetch_fixed_multi5_" in command and (
                "train.py" in command or "conservative_cuda_training.py" in command):
            raise RuntimeError("A five-item trainer already exists")
    if shutil.disk_usage(root).free < 32 * 1024 ** 3:
        raise RuntimeError("Need at least 32 GiB free for both runs")
    free_memory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
    if len(free_memory.splitlines()) < 2 or any(int(v.strip()) < 14000 for v in free_memory.splitlines()[:2]):
        raise RuntimeError("GPU0 and GPU1 must each have at least 14 GB free")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    status_dir = root / "outputs/training_resumes" / run_id
    status_dir.mkdir(parents=True, exist_ok=False)
    subprocess.run([sys.executable, str(root / "validate_all_item_data.py"),
                    "--output", str(status_dir / "training_data_manifest.json")],
                   stdout=subprocess.DEVNULL, check=True)
    audit_record = None
    if args.mask_audit is not None:
        audit_path = args.mask_audit.resolve()
        audit = json.loads(audit_path.read_text())
        current_manifest = json.loads((status_dir / "training_data_manifest.json").read_text())
        if (audit.get("ready") is not True or audit.get("training_trajectories") != 150
                or audit.get("training_data_manifest") != current_manifest):
            raise RuntimeError("Training-mask audit is incomplete or refers to different data")
        shutil.copy2(audit_path, status_dir / "training_mask_audit.json")
        audit_record = {"path": str(audit_path), "sha256": checksum(audit_path)}
    records = {}
    for run in manifest["runs"]:
        variant = run["variant"]
        if variant not in ("scratch", "warm") or variant in records:
            raise RuntimeError("Unexpected pause variants")
        source = Path(run["checkpoint"])
        if source.parent.parent != manifest_path.parent:
            raise RuntimeError("Checkpoint is outside the selected snapshot")
        if checksum(source) != run["checkpoint_sha256"]:
            raise RuntimeError(f"{variant}: checkpoint checksum mismatch")
        payload = torch.load(source, map_location="cpu", pickle_module=dill)
        if not {"model", "optimizer", "lr_scheduler"}.issubset(payload["state_dicts"]):
            raise RuntimeError(f"{variant}: missing continuation state")
        epoch = int(dill.loads(payload["pickles"]["epoch"])) + 1
        if epoch != run["completed_checkpoint_epochs"]:
            raise RuntimeError("Pause epoch does not match checkpoint")
        output = root / "outputs" / f"fetch_fixed_multi5_{variant}150_v1"
        saved_config = source.parent / "config.yaml"
        cfg = OmegaConf.load(saved_config)
        for key in ("training.num_epochs", "training.gradient_accumulate_every",
                    "training.lr_scheduler", "training.lr_warmup_steps", "optimizer.lr",
                    "task.dataset_paths", "task.dataset.validation_zarr_paths", "dataloader.batch_size"):
            if OmegaConf.select(cfg, key) != OmegaConf.select(payload["cfg"], key):
                raise RuntimeError(f"{variant}: incompatible resume config: {key}")
        if cfg.training.num_epochs != 125 or cfg.training.use_ema:
            raise RuntimeError("Unexpected training schedule")
        current_data = (status_dir / "training_data_manifest.json").read_bytes()
        for path in (source.parent / "training_data_manifest.json", output / "training_data_manifest.json"):
            if path.read_bytes() != current_data:
                raise RuntimeError(f"{variant}: dataset manifest changed")
        records[variant] = {"checkpoint": str(source), "checkpoint_sha256": run["checkpoint_sha256"],
                            "completed_source_epochs": epoch, "next_display_epoch": epoch + 1,
                            "source_global_step": int(dill.loads(payload["pickles"]["global_step"])),
                            "config": str(saved_config), "output": str(output),
                            "gpu": 1 if variant == "scratch" else 0,
                            "backend": run["backend"], "random_state_restored": False,
                            "status": "verified"}
        del payload, cfg
        gc.collect()
        print("VERIFIED " + json.dumps(records[variant]), flush=True)
    if set(records) != {"scratch", "warm"}:
        raise RuntimeError("Both experiment variants are required")
    status = {"started_at": datetime.now().isoformat(), "pause_manifest": str(manifest_path),
              "target_epochs": 125, "runs": records, "training_mask_audit": audit_record,
              "extra_milestone_copies": not args.no_milestone_copies,
              "evaluation": "disabled_train_only" if args.train_only else "queued_after_both_trainers"}
    status_path = status_dir / "resume_status.json"
    write_status(status_path, status)
    children = {}
    streams = []
    for variant in ("scratch", "warm"):
        run = records[variant]
        output = Path(run["output"])
        log = output / "logs.json.txt"
        if log.exists():
            log.rename(output / f"logs.before_resume_{run_id}.json.txt")
        environment = os.environ.copy()
        environment.update({"CUDA_VISIBLE_DEVICES": str(run["gpu"]), "XFORMERS_DISABLED": "1",
                            "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                            "PYTHONPATH": str(root) + ":" + str(dex) + ":" + environment.get("PYTHONPATH", "")})
        entry = dex / "train.py"
        if variant == "warm":
            entry = root / "conservative_cuda_training.py"
            environment["CUDA_LAUNCH_BLOCKING"] = "1"
        else:
            environment.pop("CUDA_LAUNCH_BLOCKING", None)
        command = [sys.executable, "-u", str(entry), "--config-path", str(Path(run["config"]).parent),
                   "--config-name", "config", f"hydra.run.dir={output}", "training.resume=true",
                   "training.checkpoint_every=1", "checkpoint.topk.k=1",
                   f"++training.resume_checkpoint_path='{run['checkpoint']}'"]
        if args.no_milestone_copies:
            command.append("++training.save_milestone_copies=false")
        log_path = status_dir / f"{variant}.log"
        stream = log_path.open("w")
        streams.append(stream)
        child = subprocess.Popen(command, cwd=dex, env=environment, stdout=stream,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        children[variant] = child
        run.update({"pid": child.pid, "log": str(log_path), "status": "running"})
        write_status(status_path, status)
        print("STARTED " + json.dumps(run), flush=True)
    while children:
        for variant, child in list(children.items()):
            code = child.poll()
            if code is not None:
                records[variant].update({"status": "exited", "returncode": code,
                                         "exited_at": datetime.now().isoformat()})
                write_status(status_path, status)
                print("TRAINER_EXIT " + json.dumps(records[variant]), flush=True)
                del children[variant]
        if children:
            time.sleep(20)
    for stream in streams:
        stream.close()
    for run in records.values():
        output = Path(run["output"])
        if run["returncode"] != 0 or not (output / "training_complete.json").is_file() or not (output / "checkpoints/final.ckpt").is_file():
            status["evaluation"] = "blocked_by_incomplete_training"
            write_status(status_path, status)
            raise RuntimeError("Training incomplete; evaluation will not start")
    if args.train_only:
        status["evaluation"] = "disabled_train_only"
        status["training_completed_at"] = datetime.now().isoformat()
        write_status(status_path, status)
        return
    status["evaluation"] = "running_with_grounding_gate"
    write_status(status_path, status)
    result = subprocess.run(["bash", str(root / "evaluate_full_item_models_20261020.sh")], cwd=root)
    status["evaluation"] = "finished" if result.returncode == 0 else "failed"
    write_status(status_path, status)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
