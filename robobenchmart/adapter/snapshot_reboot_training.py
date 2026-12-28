"""Back up latest completed epochs after a reboot, without live-process state."""
import fcntl
import gc
import hashlib
import json
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
from zoneinfo import ZoneInfo

import dill
import torch


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    root = Path(__file__).resolve().parent
    lock = (root / "data/after_contact_collection.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    processes = subprocess.check_output(["ps", "-eo", "args="], text=True)
    for command in processes.splitlines():
        if "fetch_fixed_multi5_" in command and any(
                name in command for name in ("train.py", "conservative_cuda_training.py")):
            raise RuntimeError("A five-item trainer is already running")
    sources = {variant: root / "outputs" / f"fetch_fixed_multi5_{variant}150_v1"
               for variant in ("scratch", "warm")}
    required = sum((run / "checkpoints/latest.ckpt").stat().st_size for run in sources.values())
    if shutil.disk_usage(root).free < required + 32 * 1024 ** 3:
        raise RuntimeError("Not enough space to back up checkpoints and safely resume")
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    destination = root / "outputs/training_pauses" / now.strftime("%Y%m%d_%H%M%S")
    destination.mkdir(parents=True, exist_ok=False)
    report = {"created_at": now.isoformat(), "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
              "mode": "reboot_epoch_checkpoint_backup", "queue_pid": None,
              "requires_same_live_process_for_current_step": False, "runs": []}
    for variant, run in sources.items():
        folder = destination / variant
        folder.mkdir()
        source = run / "checkpoints/latest.ckpt"
        before = source.stat()
        digest = checksum(source)
        target = folder / "checkpoint.ckpt"
        shutil.copy2(source, target)
        if source.stat().st_mtime_ns != before.st_mtime_ns or checksum(target) != digest:
            raise RuntimeError("Checkpoint changed or backup is corrupt")
        for src, name in ((run / ".hydra/config.yaml", "config.yaml"),
                          (run / "training_data_manifest.json", "training_data_manifest.json"),
                          (run / "normalizer.pkl", "normalizer.pkl")):
            shutil.copy2(src, folder / name)
        payload = torch.load(target, map_location="cpu", pickle_module=dill)
        if not {"model", "optimizer", "lr_scheduler"}.issubset(payload["state_dicts"]):
            raise RuntimeError("Checkpoint lacks continuation state")
        record = {"variant": variant, "source_checkpoint": str(source), "checkpoint": str(target),
                  "checkpoint_sha256": digest,
                  "completed_checkpoint_epochs": int(dill.loads(payload["pickles"]["epoch"])) + 1,
                  "checkpoint_global_step": int(dill.loads(payload["pickles"]["global_step"])),
                  "checkpoint_state_keys": list(payload["state_dicts"]),
                  "backend": "math_sdpa_no_mha_fastpath" if variant == "warm" else "original"}
        report["runs"].append(record)
        print(json.dumps(record), flush=True)
        del payload
        gc.collect()
    path = destination / "pause_manifest.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print("PAUSE_MANIFEST " + str(path), flush=True)


if __name__ == "__main__":
    main()
