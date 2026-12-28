"""Back up durable epoch checkpoints separately from suspended live progress."""
from datetime import datetime
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import dill
import torch


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-status", type=Path)
    parser.add_argument("--queue-pid", type=int, default=11135)
    args = parser.parse_args()
    previous = json.loads(args.resume_status.read_text()) if args.resume_status else None
    trainers = [(variant, previous["runs"][variant]["pid"]) for variant in ("scratch", "warm")] if previous else [("scratch", 5136), ("warm", 11245)]
    root = Path(__file__).resolve().parent
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    destination = root / "outputs/training_pauses" / stamp
    destination.mkdir(parents=True, exist_ok=False)
    report = {"created_at": datetime.now().isoformat(),
              "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
              "queue_pid": args.queue_pid, "mode": "SIGSTOP_live_state_plus_epoch_checkpoint_backup",
              "requires_same_live_process_for_current_step": True, "runs": []}
    if args.resume_status:
        report["resume_status_path"] = str(args.resume_status.resolve())
    for variant, pid in trainers:
        process = Path(f"/proc/{pid}")
        stat = (process / "stat").read_text().split()
        if stat[2] not in ("T", "t"):
            raise RuntimeError(f"{variant} is not suspended")
        run = root / "outputs" / f"fetch_fixed_multi5_{variant}150_v1"
        if str(run) not in (process / "cmdline").read_bytes().replace(b"\0", b" ").decode():
            raise RuntimeError("Unexpected process identity")
        folder = destination / variant
        folder.mkdir()
        source = run / "checkpoints/latest.ckpt"
        target = folder / "checkpoint.ckpt"
        checksum = sha256(source)
        prior = previous["runs"][variant] if previous else None
        if prior and checksum == prior["checkpoint_sha256"] and sha256(Path(prior["checkpoint"])) == checksum:
            os.link(prior["checkpoint"], target)
        else:
            shutil.copy2(source, target)
        if checksum != sha256(target):
            raise RuntimeError("Checkpoint checksum mismatch")
        for name, output in [(run / ".hydra/config.yaml", "config.yaml"),
                             (run / "training_data_manifest.json", "training_data_manifest.json"),
                             (run / "normalizer.pkl", "normalizer.pkl")]:
            shutil.copy2(name, folder / output)
        payload = torch.load(target, map_location="cpu", pickle_module=dill)
        states = payload["state_dicts"]
        if not {"model", "optimizer", "lr_scheduler"}.issubset(states):
            raise RuntimeError("Checkpoint lacks continuation state")
        with (run / "logs.json.txt").open("rb") as stream:
            stream.seek(max(0, (run / "logs.json.txt").stat().st_size - 4096))
            lines = stream.read().decode(errors="replace").splitlines()
        live = None
        for line in reversed(lines):
            try:
                live = json.loads(line)
                break
            except ValueError:
                continue
        entry = {"variant": variant, "pid": pid, "process_start_ticks": stat[21],
                 "checkpoint": str(target), "checkpoint_sha256": checksum,
                 "completed_checkpoint_epochs": int(dill.loads(payload["pickles"]["epoch"])) + 1,
                 "checkpoint_global_step": int(dill.loads(payload["pickles"]["global_step"])),
                 "checkpoint_state_keys": list(states), "live_last_log": live,
                 "backend": "math_sdpa_no_mha_fastpath" if variant == "warm" else "original"}
        del payload, states
        report["runs"].append(entry)
        print(json.dumps(entry), flush=True)
    path = destination / "pause_manifest.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print("PAUSE_MANIFEST " + str(path), flush=True)


if __name__ == "__main__":
    main()
