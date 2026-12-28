"""Release only the suspended experiment processes recorded in a saved snapshot."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import time


def processes():
    result = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
            result[int(path.parent.name)] = (int(fields[1]), fields[0], fields[19])
        except (OSError, ValueError, IndexError):
            continue
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    report = json.loads(args.manifest.read_text())
    if Path("/proc/sys/kernel/random/boot_id").read_text().strip() != report["boot_id"]:
        raise RuntimeError("Server rebooted; old process IDs are not safe to signal")
    table = processes()
    roots = {report["queue_pid"]}
    for run in report["runs"]:
        if not Path(run["checkpoint"]).is_file():
            raise RuntimeError("Missing saved checkpoint")
        required = {"model", "optimizer", "lr_scheduler"}
        if not required.issubset(run["checkpoint_state_keys"]):
            raise RuntimeError("Incomplete checkpoint state")
        pid = run["pid"]
        if pid not in table or table[pid][1:] != ("T", run["process_start_ticks"]):
            raise RuntimeError(f"Suspended trainer identity changed: {pid}")
        roots.add(pid)
    queue = Path(f"/proc/{report['queue_pid']}/cmdline").read_bytes()
    if not any(name in queue for name in (b"recover_warm_cuda_20261021.sh", b"resume_saved_training.py")):
        raise RuntimeError("Unexpected queue process")
    owned = set(roots)
    while True:
        expanded = owned | {pid for pid, (parent, _, _) in table.items() if parent in owned}
        if expanded == owned:
            break
        owned = expanded

    def alive(pid):
        current = processes().get(pid)
        return current is not None and current[1] != "Z" and current[2] == table[pid][2]

    for pid in sorted(owned):
        if alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
                if table[pid][1] in ("T", "t"):
                    os.kill(pid, signal.SIGCONT)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 10
    while any(alive(pid) for pid in owned) and time.monotonic() < deadline:
        time.sleep(0.5)
    for pid in sorted(owned):
        if alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    time.sleep(1)
    if any(alive(pid) for pid in owned):
        raise RuntimeError("Some owned processes remain active")
    report.update({"released_at": datetime.now().isoformat(),
                   "mode": "terminated_epoch_checkpoint_resume",
                   "requires_same_live_process_for_current_step": False,
                   "discarded_uncheckpointed_progress": True,
                   "terminated_process_ids": sorted(owned), "queue_status": "stopped"})
    temporary = args.manifest.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.manifest)
    if "resume_status_path" in report:
        path = Path(report["resume_status_path"])
        status = json.loads(path.read_text())
        for run in status["runs"].values():
            run["status"] = "paused_by_user"
        status.update({"evaluation": "paused_by_user", "paused_at": report["released_at"],
                       "new_pause_manifest": str(args.manifest.resolve())})
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(status, indent=2) + "\n")
        temporary.replace(path)
    print(json.dumps({"released": True, "processes": sorted(owned),
                      "manifest": str(args.manifest)}), flush=True)


if __name__ == "__main__":
    main()
