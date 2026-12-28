"""Use the original Fanta Qwen/SAM/Cutie frontend after the catalog queue exits."""
import fcntl
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from evaluate_paused_nonfanta import sha256, write_json
from evaluate_remaining_then_resume import resume_gate, records
from export_verified_success_video import export, export_stage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary-output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    primary = args.primary_output.resolve() if args.primary_output else root / "evaluations/remaining_items_s60_w15_20261027"
    output = primary / "fanta_original_frontend"
    output.mkdir(exist_ok=True)
    status_path = output / "status.json"
    state = {"status": "waiting_primary_queue", "training": "not_started"}
    write_json(status_path, state)
    while True:
        path = primary / "queue_status.json"
        if path.exists():
            previous = json.loads(path.read_text())
            if previous["status"] in ("blocked_missing_verified_successes", "failed", "success_videos_ready_training_launched"):
                break
        launcher = primary / "coordinator_recovery1_launch.json"
        if launcher.exists() and not (Path("/proc") / str(json.loads(launcher.read_text())["pid"])).exists():
            state.update(status="failed_primary_coordinator_missing", training="not_started")
            write_json(status_path, state)
            return
        time.sleep(20)
    if previous["status"] == "success_videos_ready_training_launched":
        state.update(status="primary_already_resumed_training")
        write_json(status_path, state)
        return
    lock = (root / "data/after_contact_collection.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = json.loads((primary / "protocol.json").read_text())
    write_json(output / "protocol.json", {"checkpoint_variants": protocol["checkpoints"],
               "frontend": "original Qwen instruction/box -> SAM -> Cutie; native 256px head RGB",
               "reason": "Catalog-derived Fanta masks rejected independent initial-instance audit; do not use them",
               "GT": "audit and green video overlays only; wrong initial masks rejected before policy movement",
               "purpose": "success-example search, not an unbiased task success rate"})
    examples = previous.get("examples", {}).copy()
    environment = os.environ.copy()
    for key in ("FETCH_GROUNDING_V3_CATALOG", "FETCH_GROUNDING_V3_ITEM", "CUDA_VISIBLE_DEVICES"):
        environment.pop(key, None)
    environment.update(FETCH_EVAL_ENV_ID="PickToBasketContFantaEnv",
        FETCH_EVAL_SCENE_DIR="/work/robot/RoboBenchMart/demo_envs/pick_to_basket",
        FETCH_EVAL_SEEDS_JSON="/work/robot/RoboBenchMart/demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_fanta_248traj_4workers.json",
        FETCH_TASK_PROMPT="Pick up the Fanta Sabor Naranja 2L bottle from the shelf and place it in the basket.",
        FETCH_POLICY_DETERMINISTIC_ACTIONS="1", FETCH_EVAL_AUDIT_TARGETS="1", FETCH_EVAL_FAIL_FAST="1",
        FETCH_EVAL_VERIFIED_VIDEO="1", XFORMERS_DISABLED="1")
    try:
        for count in (1, 10, 50):
            for variant in ("warm", "scratch"):
                group = output / f"{variant}_fanta_auto50"
                rows = records(group, "auto")
                if len(rows) < count and not any(row.get("verified_full_success") or row.get("verified_grasp_stage") for row in rows):
                    state.update(status="evaluating", variant=variant, count=count, examples=examples)
                    write_json(status_path, state)
                    with (output / f"{variant}_pass{count}.log").open("a") as log:
                        subprocess.run(["bash", str(root / "run_fetch_eval.sh"), "auto", str(count), "1",
                                        protocol["checkpoints"][variant]["path"], str(group), str(primary / "fanta_setup_manifest.json")],
                                       cwd=root, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
                for row in records(group, "auto"):
                    if row.get("verified_full_success") or row.get("verified_grasp_stage"):
                        exporter = export if row.get("verified_full_success") else export_stage
                        path = exporter(group, int(row["seed"]), "auto", "fanta", variant, primary / "verified_success_videos")
                        metadata = json.loads(path.read_text())
                        metadata["checkpoint"] = protocol["checkpoints"][variant]
                        metadata["frontend"] = "original Qwen/SAM/Cutie; not catalog grounding"
                        write_json(path, metadata)
                        examples["fanta"] = metadata
                        break
                if "fanta" in examples:
                    break
            if "fanta" in examples:
                break
        state["examples"] = examples
        if not resume_gate(examples, protocol.get("allow_oracle_resume_items", [])):
            state.update(status="blocked_missing_verified_examples", missing_items=[item for item in ("nivea", "slam", "fanta") if item not in examples])
            write_json(status_path, state)
            return
        for example in examples.values():
            for artifact in example["exports"]:
                if sha256(Path(artifact["file"])) != artifact["sha256"]:
                    raise RuntimeError("Success video validation failed")
        owned = json.loads((primary / "qwen_launch.json").read_text())["pid"]
        proc = Path("/proc") / str(owned)
        if proc.exists():
            command = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
            if "Qwen3-VL-4B-Instruct" not in command or os.getpgid(owned) != owned:
                raise RuntimeError("Qwen owner changed; will not stop unrelated process")
            os.killpg(owned, signal.SIGTERM)
            for _ in range(30):
                if not proc.exists():
                    break
                time.sleep(1)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
        pause = root / "outputs/training_pauses/20261024_214321"
        command = [sys.executable, "-u", str(root / "resume_saved_training.py"), str(pause),
                   "--train-only", "--no-milestone-copies", "--mask-audit", str(root / "audits/training_mask_resume_20261024_v1/report.json")]
        child = subprocess.Popen(command, cwd=root, env=environment, stdout=(output / "training_resume.log").open("x"),
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, close_fds=True)
        state.update(status="all_success_examples_ready_training_launched", training={"pid": child.pid, "command": command})
        write_json(status_path, state)
    except BaseException as exc:
        state.update(status="failed", error=repr(exc), training="not_started")
        write_json(status_path, state)
        raise


if __name__ == "__main__":
    main()
