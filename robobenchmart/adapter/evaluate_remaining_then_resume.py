"""Search held-out non-cereal successes, verify videos, then resume both trainers."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from evaluate_paused_nonfanta import planner_ready, sha256, write_json
from export_verified_success_video import export, export_stage
from verified_video_metrics import verified_success


ITEMS = {"nivea": ("PickToBasketContNiveaEnv", "Nivea Body Milk bottle"),
         "slam": ("PickToBasketContSlamEnv", "SLAM luncheon meat can"),
         "fanta": ("PickToBasketContFantaEnv", "Fanta Sabor Naranja 2L bottle")}


def resume_gate(examples, allow_oracle_items=()):
    def accepted(example):
        if example.get("human_review", {}).get("accepted") is False:
            return False
        result = example.get("result", {})
        full = example.get("verified_full_success") is True and verified_success(result)
        stage = (example.get("verified_grasp_stage") is True and result.get("verified_grasp_stage") is True
                 and result.get("stage_tracking_verdict", {}).get("passed") is True
                 and result.get("stage_evidence", {}).get("body_lock_valid_at_event") is True)
        permitted = (example.get("mode") == "auto" or
                     (example.get("mode") == "oracle" and example.get("item") in allow_oracle_items))
        return permitted and (full or stage)
    return all(item in examples and examples[item].get("item") == item and accepted(examples[item]) for item in ITEMS)


def records(group, mode):
    path = group / f"results_{mode}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pause", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--fanta-probes", type=Path, required=True)
    parser.add_argument("--policy-entrypoint", type=Path)
    parser.add_argument("--items", nargs="+", choices=tuple(ITEMS), default=list(ITEMS))
    parser.add_argument("--passes", nargs="+", type=int, choices=(1, 10, 50), default=[1, 10, 50])
    parser.add_argument("--oracle-primary-items", nargs="*", choices=tuple(ITEMS), default=[])
    args = parser.parse_args()
    if len(set(args.items)) != len(args.items) or args.passes != sorted(set(args.passes)):
        parser.error("Items must be unique and passes must be strictly increasing")
    root = Path(__file__).resolve().parent
    dex, rbm = Path.home() / "robot/dexgraspvla", Path.home() / "robot/RoboBenchMart"
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    lock = (root / "data/after_contact_collection.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ps = subprocess.check_output(["ps", "-eo", "args="], text=True)
    if any("fetch_fixed_multi5_" in row and ("train.py" in row or "conservative_cuda_training.py" in row) for row in ps.splitlines()):
        raise RuntimeError("Do not evaluate alongside live trainers")
    pause = json.loads(args.pause.read_text())
    checkpoints = {}
    for run in pause["runs"]:
        if sha256(Path(run["checkpoint"])) != run["checkpoint_sha256"]:
            raise ValueError("Checkpoint hash mismatch")
        checkpoints[run["variant"]] = {"path": run["checkpoint"], "sha256": run["checkpoint_sha256"],
                                        "completed_epochs": run["completed_checkpoint_epochs"]}
    if set(checkpoints) != {"scratch", "warm"}:
        raise ValueError("Two variants required")
    old_probes = root / "audits/grounding_v3_20261023/validation_probes/results.jsonl"
    probes = [json.loads(line) for p in (old_probes, args.fanta_probes) for line in p.read_text().splitlines() if line.strip()]
    readiness = {}
    for item in ITEMS:
        tests = [row for row in probes if row["item"] == item and not row.get("catalog_reference", True)]
        passed = [row for row in tests if row.get("status") == "box_returned"
                  and (row.get("best_sku", {}).get("iou") or 0) >= 0.5
                  and (row.get("sam_best_sku", {}).get("iou") or 0) >= 0.5]
        readiness[item] = {"probes": len(tests), "passed": len(passed),
                           "accepted": len(tests) >= 3 and len(passed) == len(tests)}
    write_json(output / "initial_localization_readiness.json", readiness)
    specs = {}
    for item, (env_id, product) in ITEMS.items():
        folder = "fanta_100" if item == "fanta" else item + "_75"
        path = output / "fanta_setup_manifest.json" if item == "fanta" else root / "data" / folder / "split_manifest.json"
        data = json.loads(path.read_text())
        seeds = [int(row["seed"]) for row in data["validation"]["episodes"]]
        if len(set(seeds)) != 50 or set(seeds) & {int(row["seed"]) for row in data["train"]["episodes"]}:
            raise ValueError("Invalid disjoint validation split")
        specs[item] = {"env_id": env_id, "product": product, "manifest": str(path), "seeds": seeds,
                       "manifest_sha256": sha256(path)}
    protocol = {"checkpoints": checkpoints, "items": specs, "robot": "fixed-base fixed-torso Fetch 7+1",
                "purpose": "success example search; early stopping; NOT an unbiased success-rate benchmark",
                "mode": "automatic Qwen SKU verification + SAM + Cutie; oracle diagnostics separately labeled",
                "resume_requires": "one verified AUTOMATIC grasp/lift stage OR full pick-to-basket video for EVERY non-cereal item; user explicitly accepts stage success",
                "GT_use": "read-only per-frame audit, initial rejection and green overlays; never policy inputs in auto mode",
                "grounding_inputs": "RGB, training-only catalog and calibrated gripper projection",
                "official_score": False, "horizon": 500, "audit_stride": 1,
                "code_sha256": {p: sha256(root / p) for p in ("eval_fixed_arm.py", "fetch_policy_server.py",
                    "grounding_v3.py", "verified_video_metrics.py", "export_verified_success_video.py")},
                "catalog_sha256": {p.name: sha256(p) for p in args.catalog.glob("*.png")}}
    if args.policy_entrypoint is not None:
        protocol["slam_frontend"] = {"path": str(args.policy_entrypoint.resolve()),
                                     "sha256": sha256(args.policy_entrypoint),
                                     "helper_sha256": sha256(root / "rgb_tracking_guard.py"),
                                     "version": "RGB motion/appearance confidence + SAM/Cutie v4; no simulator truth"}
    if args.items != list(ITEMS) or args.passes != [1, 10, 50]:
        protocol["search_schedule"] = {"items": args.items, "passes": args.passes,
                                      "resume_gate_still_requires_all_items": True}
    if args.oracle_primary_items:
        protocol["allow_oracle_resume_items"] = args.oracle_primary_items
        protocol["resume_requires"] = (
            "one verified grasp/lift stage OR full pick-to-basket video per item; "
            "oracle masks permitted ONLY for explicitly listed allow_oracle_resume_items; "
            "all other items require automatic masks")
        protocol["mode"] = "automatic masks plus separately labeled user-authorized oracle-mask primary comparisons"
        protocol["GT_use"] = (
            "Oracle primary items receive simulation instance masks as policy inputs; "
            "auto mode uses truth only for audit, initial rejection and overlays")
    if (output / "reused_results.json").exists():
        protocol["reused_results"] = json.loads((output / "reused_results.json").read_text())
    if (output / "protocol.json").exists() and json.loads((output / "protocol.json").read_text()) != protocol:
        raise ValueError("Experiment output already has a different protocol")
    write_json(output / "protocol.json", protocol)
    state = {"status": "starting", "started_at": datetime.now().isoformat(), "active": None,
             "examples": {}, "training": "blocked_until_all_success_videos", "groups": {}}
    write_json(output / "queue_status.json", state)
    deadline = time.monotonic() + 600
    while not planner_ready():
        if time.monotonic() > deadline:
            raise RuntimeError("Qwen planner is not ready")
        time.sleep(2)

    def archive_group(group, item, variant, mode):
        rows = records(group, mode)
        state["groups"][group.name] = {"completed": len(rows), "environment_successes": sum(row.get("success") is True for row in rows),
                                     "verified_successes": sum(row.get("verified_full_success") is True for row in rows),
                                     "verified_grasp_stages": sum(row.get("verified_grasp_stage") is True for row in rows)}
        for row in rows:
            if row.get("verified_full_success") is True or row.get("verified_grasp_stage") is True:
                exporter = export if row.get("verified_full_success") is True else export_stage
                path = exporter(group, int(row["seed"]), mode, item, variant, output / "verified_success_videos")
                metadata = json.loads(path.read_text())
                metadata["checkpoint"] = checkpoints[variant]
                if item == "slam" and mode == "auto" and args.policy_entrypoint is not None:
                    metadata["frontend"] = protocol["slam_frontend"]
                write_json(path, metadata)
                if mode == "auto" or item in args.oracle_primary_items:
                    state["examples"][item] = metadata
        write_json(output / "queue_status.json", state)
        return rows

    def run_group(item, variant, mode, count):
        spec = specs[item]
        group = output / f"{variant}_{item}_{mode}50"
        prior = records(group, mode)
        if len(prior) >= count or any(row.get("verified_full_success") is True or row.get("verified_grasp_stage") is True for row in prior):
            archive_group(group, item, variant, mode)
            return group
        ood = item == "slam"
        scene = rbm / "demo_envs" / ("test_unseen_items_pick_to_basket_validation" if ood else
                ("pick_to_basket" if item == "fanta" else "pick_to_basket_validation"))
        seeds = root / "data/ood_8scenes_248seeds.json" if ood else rbm / f"demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_{item}_248traj_4workers.json"
        environment = os.environ.copy()
        environment.update(FETCH_EVAL_ENV_ID=spec["env_id"], FETCH_EVAL_SCENE_DIR=str(scene),
            FETCH_EVAL_SEEDS_JSON=str(seeds), FETCH_EVAL_NO_DEBUG_SEED="1" if ood else "0",
            FETCH_TASK_PROMPT=f"Pick up the {spec['product']} from the shelf and place it in the basket.",
            FETCH_POLICY_DETERMINISTIC_ACTIONS="1", FETCH_EVAL_AUDIT_TARGETS="1", FETCH_EVAL_FAIL_FAST="1",
            FETCH_EVAL_VERIFIED_VIDEO="1", XFORMERS_DISABLED="1", FETCH_GROUNDING_V3_CATALOG=str(args.catalog.resolve()),
            FETCH_GROUNDING_V3_ITEM=item)
        if item == "slam" and mode == "auto" and args.policy_entrypoint is not None:
            environment["FETCH_POLICY_ENTRYPOINT"] = str(args.policy_entrypoint.resolve())
        state.update(status="evaluating", active={"item": item, "variant": variant, "mode": mode, "count": count})
        write_json(output / "queue_status.json", state)
        print("START " + json.dumps(state["active"]), flush=True)
        log = output / f"{variant}_{item}_{mode}_pass{count}.log"
        with log.open("a") as stream:
            subprocess.run(["bash", str(root / "run_fetch_eval.sh"), mode, str(count), "1",
                            checkpoints[variant]["path"], str(group), spec["manifest"]],
                           cwd=root, env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True)
        rows = records(group, mode)
        if any(row.get("status") == "exception" for row in rows):
            raise RuntimeError(f"Infrastructure failure in {group}")
        archive_group(group, item, variant, mode)
        print("RESULT " + json.dumps(state["groups"][group.name]), flush=True)
        return group

    try:
        for count in args.passes:
            for item in args.items:
                primary_mode = "oracle" if item in args.oracle_primary_items else "auto"
                if item in state["examples"] or (primary_mode == "auto" and not readiness[item]["accepted"]):
                    continue
                variants = ("warm", "scratch") if item == "fanta" else ("scratch", "warm")
                for variant in variants:
                    run_group(item, variant, primary_mode, count)
                    if item in state["examples"]:
                        break
                    if count == 1 and primary_mode == "auto":
                        run_group(item, variant, "oracle", 1)
            if resume_gate(state["examples"], args.oracle_primary_items):
                break
        if not resume_gate(state["examples"], args.oracle_primary_items):
            state.update(status="blocked_missing_verified_successes", active=None,
                         missing_items=[item for item in ITEMS if item not in state["examples"]],
                         training="not_started_user_success_condition_not_met")
            write_json(output / "queue_status.json", state)
            return
        # Recheck exported files, not just environment flags, before freeing the planner.
        for example in state["examples"].values():
            for artifact in example["exports"]:
                if sha256(Path(artifact["file"])) != artifact["sha256"]:
                    raise ValueError("Success video is missing or corrupt")
        qwen = json.loads((output / "qwen_launch.json").read_text())
        pid = qwen["pid"]
        proc = Path("/proc") / str(pid)
        if proc.exists():
            cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
            if "Qwen3-VL-4B-Instruct" not in cmd or os.getpgid(pid) != pid:
                raise RuntimeError("Planner identity changed; do not stop unrelated process")
            os.killpg(pid, signal.SIGTERM)
            for _ in range(30):
                if not proc.exists():
                    break
                time.sleep(1)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
        py = dex / "venvs/dexgraspvla-full/bin/python"
        command = [str(py), "-u", str(root / "resume_saved_training.py"), str(args.pause.parent.resolve()),
                   "--train-only", "--no-milestone-copies", "--mask-audit",
                   str(root / "audits/training_mask_resume_20261024_v1/report.json")]
        log = (output / "training_resume.log").open("x")
        child = subprocess.Popen(command, cwd=root, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True, close_fds=True)
        state.update(status="success_videos_ready_training_launched", active=None,
                     training={"pid": child.pid, "command": command, "log": str(output / "training_resume.log")})
        write_json(output / "queue_status.json", state)
    except BaseException as exc:
        state.update(status="failed", error=repr(exc), training="not_started", failed_at=datetime.now().isoformat())
        write_json(output / "queue_status.json", state)
        raise


if __name__ == "__main__":
    main()
