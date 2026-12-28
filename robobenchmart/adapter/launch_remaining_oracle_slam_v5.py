"""Replace the stopped, invalid tracking search without rerunning completed seeds."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from evaluate_paused_nonfanta import sha256, write_json


def main():
    root = Path(__file__).resolve().parent
    old = root / "evaluations/remaining_items_s60_w15_rgbflow_v4_20261027"
    source = root / "evaluations/remaining_items_s60_w15_20261027"
    output = root / "evaluations/remaining_items_s60_w15_oracle_slam_v5_20261027"
    if output.exists():
        raise RuntimeError("Refusing to launch a duplicate experiment")
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        except (OSError, UnicodeError):
            continue
        if str(root / "eval_fixed_arm.py") in cmd or str(root / "run_fetch_eval.sh") in cmd:
            raise RuntimeError("An evaluation episode is still active; wait for it to finish")
    for pid, needle in ((735025, "fanta_direct_after_remaining.py"),
                        (735024, "evaluate_remaining_then_resume.py")):
        proc = Path("/proc") / str(pid)
        if proc.exists():
            cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
            if needle not in cmd or str(old) not in cmd:
                raise RuntimeError("Prior process identity changed")
            os.kill(pid, signal.SIGTERM)
            os.kill(pid, signal.SIGCONT)
    time.sleep(2)
    for pid in (735024, 735025):
        proc = Path("/proc") / str(pid)
        if proc.exists() and (proc / "stat").read_text().split()[2] != "Z":
            raise RuntimeError("Prior coordinator has not exited")
    previous = json.loads((old / "queue_status.json").read_text())
    previous.update(status="superseded_tracking_validation_failed", active=None,
                    training="not_started", replacement=str(output),
                    reason="Slam v4 dynamic tracking failed per-frame instance audit")
    write_json(old / "queue_status.json", previous)
    output.mkdir()
    for name in ("fanta_setup_manifest.json", "qwen_launch.json"):
        shutil.copy2(source / name, output / name)
    reused = []
    for variant in ("scratch", "warm"):
        for item, modes in (("nivea", ("auto", "oracle")), ("slam", ("oracle",))):
            for mode in modes:
                name = f"{variant}_{item}_{mode}50"
                original = source / name
                results = original / f"results_{mode}.jsonl"
                if results.exists():
                    shutil.copytree(original, output / name)
                    reused.append({"group": name, "source": str(original), "results_sha256": sha256(results)})
    write_json(output / "reused_results.json", reused)
    write_json(output / "user_authorization.json", {
        "oracle_resume_items": ["slam"],
        "confirmation": "User explicitly permits truth-mask grasp-stage success to trigger resume for Slam",
        "other_items": "Nivea and Fanta still require automatic masks",
        "search_limit": "First 10 pre-fixed held-out seeds per checkpoint; early-stop on verified success",
        "prior_weights": "Scratch 60 completed epochs; warm 15 completed epochs; no new training yet"})
    command = [sys.executable, "-u", str(root / "evaluate_remaining_then_resume.py"),
               "--output", str(output), "--pause", str(root / "outputs/training_pauses/20261024_214321/pause_manifest.json"),
               "--catalog", str(root / "assets/remaining_items_catalog_20261027"),
               "--fanta-probes", str(source / "grounding/fanta_probes/results.jsonl"),
               "--items", "slam", "nivea", "--passes", "1", "10", "--oracle-primary-items", "slam"]
    with (output / "coordinator.log").open("x") as log:
        coordinator = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
    write_json(output / "coordinator_recovery1_launch.json", {"pid": coordinator.pid, "command": command})
    followup_command = [sys.executable, "-u", str(root / "fanta_direct_after_remaining.py"), "--primary-output", str(output)]
    with (output / "fanta_followup.log").open("x") as log:
        followup = subprocess.Popen(followup_command, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
    write_json(output / "launch.json", {"coordinator_pid": coordinator.pid, "fanta_followup_pid": followup.pid,
                                       "coordinator_command": command, "followup_command": followup_command})
    print(json.dumps({"output": str(output), "coordinator": coordinator.pid, "followup": followup.pid}))


if __name__ == "__main__":
    main()
