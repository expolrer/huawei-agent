"""Matched automatic/oracle-mask evaluation of paused five-item controllers."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from urllib.request import urlopen

ITEMS = {
    "nivea": ("PickToBasketContNiveaEnv", "Nivea Body Milk bottle"),
    "stars": ("PickToBasketContStarsEnv", "Nestle Honey Stars cereal box"),
    "nestle": ("PickToBasketContNestleEnv", "Nestle Fitness Chocolate Cereals box"),
    "slam": ("PickToBasketContSlamEnv", "SLAM luncheon meat can"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def summarize(path, expected):
    records = []
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                records.append(json.loads(line))
    seeds = [int(row["seed"]) for row in records]
    if len(seeds) != len(set(seeds)) or not set(seeds).issubset(expected):
        raise ValueError(f"Duplicate or unexpected evaluation seeds: {path}")
    infrastructure_errors = sum(row["status"] == "exception" for row in records)
    initialized_wrong = 0
    initialization_failed = 0
    audited = 0
    for row in records:
        initial = row.get("initial_target_audit")
        if initial:
            audited += 1
            initialization_failed += bool(initial["initialization_failed"])
            iou = initial["sku_best_instance"].get("iou")
            if iou is not None and iou < 0.5:
                initialized_wrong += 1
    successes = sum(bool(row["success"]) for row in records)
    visible_tracking=lost_tracking=longest_loss=0
    for record in records:
        audit=path.parent/f"seed_{record['seed']:06d}_{record.get('mask_mode','auto')}_target_audit.jsonl"
        if not audit.exists():
            continue
        run=0
        for line in audit.read_text().splitlines():
            frame=json.loads(line)
            metric=frame.get("grounded_instance")
            if metric is None:
                continue
            visible=metric["target_area"]>=15
            lost=visible and (metric.get("iou") or 0)<0.1
            visible_tracking+=visible
            lost_tracking+=lost
            run=run+1 if lost else 0
            longest_loss=max(longest_loss,run)
    complete = len(records) == len(expected) and infrastructure_errors == 0
    return {"attempted": len(records), "expected": len(expected), "successes": successes,
            "complete": complete, "success_rate": successes / len(expected) if complete else None,
            "infrastructure_errors": infrastructure_errors, "audited_episodes": audited,
            "initial_target_initialization_failures": initialization_failed,
            "tracking_visible_samples":visible_tracking,"tracking_lost_visible_samples":lost_tracking,
            "tracking_longest_visible_loss_run":longest_loss,
            "initial_mask_below_0_5_best_sku_instance_iou": initialized_wrong}


def planner_ready():
    try:
        with urlopen("http://127.0.0.1:18001/v1/models", timeout=2) as stream:
            data = json.load(stream)
        return any(row["id"] == "Qwen3-VL-4B-Instruct" for row in data["data"])
    except (OSError, ValueError, KeyError):
        return False


def retryable_startup_timeout(returncode, previous_attempts, summary, log_text):
    return (returncode != 0 and summary["attempted"] == previous_attempts
            and summary["infrastructure_errors"] == 0
            and "Fetch policy server did not become ready" in log_text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pause", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grounding-v3-catalog", type=Path)
    parser.add_argument("--grounding-v3-results", type=Path)
    parser.add_argument("--grounding-v3-validation-results", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    dex = Path.home() / "robot/dexgraspvla"
    rbm = Path.home() / "robot/RoboBenchMart"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (root / "data/after_contact_collection.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    processes = subprocess.check_output(["ps", "-eo", "args="], text=True)
    if any("fetch_fixed_multi5_" in row and ("train.py" in row or "conservative_cuda_training.py" in row)
           for row in processes.splitlines()):
        raise RuntimeError("Training must remain paused")
    paused = json.loads(args.pause.resolve().read_text())
    checkpoints = {}
    for run in paused["runs"]:
        checkpoint = Path(run["checkpoint"])
        if sha256(checkpoint) != run["checkpoint_sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        checkpoints[run["variant"]] = {"path": str(checkpoint), "sha256": run["checkpoint_sha256"],
                                        "completed_epochs": run["completed_checkpoint_epochs"]}
    if set(checkpoints) != {"scratch", "warm"}:
        raise ValueError("Both checkpoint variants are required")
    items = {}
    for item, (env_id, product) in ITEMS.items():
        path = root / f"data/{item}_75/split_manifest.json"
        data = json.loads(path.read_text())
        seeds = [int(row["seed"]) for row in data["validation"]["episodes"]]
        training = {int(row["seed"]) for row in data["train"]["episodes"]}
        if len(seeds) != 50 or len(set(seeds)) != 50 or set(seeds) & training:
            raise ValueError(f"Invalid held-out split for {item}")
        if set(data["train_layouts"]) & set(data["validation_layouts"]):
            raise ValueError(f"Scene leakage for {item}")
        items[item] = {"env_id": env_id, "product": product, "manifest": str(path),
                       "manifest_sha256": sha256(path), "seeds": seeds}
    protocol = {"checkpoints": checkpoints, "items": items, "modes": ["oracle", "auto"],
                "total_rollouts": 800, "training_remains_paused": True,
                "official_robobenchmart_score": False, "robot": "fixed_base_fixed_torso_fetch_7plus1",
                "auto_policy_inputs": "head RGB, wrist RGB, joints; no simulator mask or segmentation",
                "oracle_policy_inputs": "same observations plus simulator instance mask",
                "automatic_grounding": "strict_sku_v2_Qwen3VL4B_SAM_Cutie",
                "auto_score_scope": "full pipeline including grounding failures, not controller-only",
                "deterministic_action_sampling": True, "max_body_drift": 0.03,
                "horizon": 500, "preparation": "same recorded preposition commands; no expert task actions",
                "first_seed_checks_count_toward_50": True}
    if args.grounding_v3_catalog is not None:
        if args.grounding_v3_results is None or args.grounding_v3_validation_results is None:
            raise ValueError("Grounding v3 requires a passed independent readiness report")
        protocol.update(automatic_grounding="rgb_catalog_candidates_robot_kinematics_Qwen_SAM_Cutie_v3_highres_tracking",
                        auto_policy_inputs="256px head RGB, wrist RGB, joints; 1024px grounding RGB and calibrated gripper projection; training-only catalog; no evaluation segmentation or object identities",
                        oracle_policy_inputs="same 256px controller RGB and joints plus the designated simulator instance mask",
                        grounding_catalog={p.name:sha256(p) for p in sorted(args.grounding_v3_catalog.glob("*.png"))},
                        grounding_code={p:sha256(root/p) for p in ("grounding_v3.py","reference_candidates.py","local_sam_grounding.py","fetch_policy_server.py","eval_fixed_arm.py")},
                        grounding_readiness_sha256=sha256(args.grounding_v3_results),
                        grounding_validation_sha256=sha256(args.grounding_v3_validation_results),
                        head_render_resolution=1024, controller_head_resolution=256,
                        tracker_input_resolution=1024,tracker_internal_resolution=768,
                        old_results="preserved separately; not merged")
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Output belongs to a different experiment")
    write_json(protocol_path, protocol)
    gate_script = root / ("grounding_readiness_v3.py" if args.grounding_v3_catalog is not None else "validate_grounding_for_eval.py")
    gate_results = args.grounding_v3_results if args.grounding_v3_catalog is not None else root / "audits/targets_20261020/strict_sku_probes/results.jsonl"
    gate = subprocess.run(["python3", str(gate_script), "--results", str(gate_results)],
                          capture_output=True, text=True)
    write_json(output / "grounding_readiness.json", {"accepted": gate.returncode == 0,
               "report": gate.stdout, "message": gate.stderr,
               "interpretation": "Automatic runs measure actual full-pipeline failures; no oracle substitution"})
    if gate.returncode != 0:
        raise RuntimeError("Grounding readiness failed; formal automatic evaluation is blocked")
    if args.grounding_v3_catalog is not None:
        validation_gate=subprocess.run(["python3",str(root/"grounding_readiness_v3.py"),
                                        "--results",str(args.grounding_v3_validation_results),
                                        "--minimum","3","--required-rate","1"],capture_output=True,text=True)
        write_json(output/"grounding_validation_readiness.json",{"accepted":validation_gate.returncode==0,
                   "report":validation_gate.stdout,"message":validation_gate.stderr})
        if validation_gate.returncode!=0:
            raise RuntimeError("Unseen-layout grounding checks failed; formal evaluation is blocked")
    state = {"started_at": datetime.now().isoformat(), "status": "starting_planner", "active": None}
    write_json(output / "queue_status.json", state)
    qwen = None
    try:
        if not planner_ready():
            qwen_log = (output / "qwen.log").open("a")
            qwen = subprocess.Popen(["bash", str(dex / "scripts/start_qwen3vl4b_planner.sh"), "0", "18001"],
                                    stdout=qwen_log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    start_new_session=True)
            deadline = time.monotonic() + 900
            while not planner_ready():
                if qwen.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Qwen planner startup failed; inspect qwen.log")
                time.sleep(2)
        print("PLANNER_READY", flush=True)
        # The first fixed seed is retained; the 50-seed pass skips it rather than rerunning.
        for count in (1, 50):
            for variant in ("scratch", "warm"):
                for item, spec in items.items():
                    for mode in (("auto","oracle") if args.grounding_v3_catalog is not None else ("oracle","auto")):
                        group = output / f"{variant}_{item}_{mode}50"
                        summary = summarize(group / f"results_{mode}.jsonl", spec["seeds"])
                        if summary["infrastructure_errors"]:
                            raise RuntimeError(f"Unresolved infrastructure errors in {group}")
                        if summary["complete"] or (count == 1 and summary["attempted"] >= 1):
                            continue
                        environment = os.environ.copy()
                        ood = item in ("nestle", "slam")
                        scene = rbm / "demo_envs" / ("test_unseen_items_pick_to_basket_validation" if ood else "pick_to_basket_validation")
                        seeds = root / "data/ood_8scenes_248seeds.json" if ood else rbm / f"demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_{item}_248traj_4workers.json"
                        environment.update({"FETCH_EVAL_ENV_ID": spec["env_id"], "FETCH_EVAL_SCENE_DIR": str(scene),
                                            "FETCH_EVAL_SEEDS_JSON": str(seeds), "FETCH_EVAL_NO_DEBUG_SEED": "1" if ood else "0",
                                            "FETCH_TASK_PROMPT": f"Pick up the {spec['product']} from the shelf and place it in the basket.",
                                            "FETCH_POLICY_DETERMINISTIC_ACTIONS": "1", "FETCH_STRICT_SKU": "1",
                                            "FETCH_EVAL_AUDIT_TARGETS": "1", "FETCH_EVAL_FAIL_FAST": "1", "XFORMERS_DISABLED": "1",
                                            "FETCH_POLICY_STARTUP_TRACE_SECONDS": "120"})
                        if args.grounding_v3_catalog is not None:
                            environment.update(FETCH_GROUNDING_V3_CATALOG=str(args.grounding_v3_catalog.resolve()),
                                               FETCH_GROUNDING_V3_ITEM=item)
                        state.update({"status": "running", "active": {"variant": variant, "item": item, "mode": mode, "pass_count": count}})
                        write_json(output / "queue_status.json", state)
                        print("START_GROUP " + json.dumps(state["active"]), flush=True)
                        previous_attempts = summary["attempted"]
                        for startup_attempt in (1, 2):
                            attempt_log = output / f"{variant}_{item}_{mode}_pass{count}_startup{startup_attempt}.log"
                            state["active"]["startup_attempt"] = startup_attempt
                            write_json(output / "queue_status.json", state)
                            with attempt_log.open("a") as log:
                                result = subprocess.run(["bash", str(root / "run_fetch_eval.sh"), mode, str(count), "1",
                                                         checkpoints[variant]["path"], str(group), spec["manifest"]],
                                                        cwd=root, env=environment, stdout=log, stderr=subprocess.STDOUT)
                            summary = summarize(group / f"results_{mode}.jsonl", spec["seeds"])
                            if startup_attempt == 1 and retryable_startup_timeout(
                                    result.returncode, previous_attempts, summary, attempt_log.read_text(errors="replace")):
                                print("STARTUP_TIMEOUT_RETRY " + json.dumps(state["active"]), flush=True)
                                time.sleep(3)
                                continue
                            break
                        write_json(group / "summary.json", summary)
                        print("GROUP_RESULT " + json.dumps({**state["active"], **summary}), flush=True)
                        if result.returncode != 0 or summary["infrastructure_errors"]:
                            raise RuntimeError(f"Evaluation stopped for infrastructure error: {group}")
                        if args.grounding_v3_catalog is not None and count==1 and mode=="auto" and (
                                summary["initial_target_initialization_failures"] or
                                summary["initial_mask_below_0_5_best_sku_instance_iou"] or
                                summary["tracking_longest_visible_loss_run"]>=2):
                            raise RuntimeError(f"New grounding failed the first closed-loop target check: {group}")
        state.update({"status": "complete", "active": None, "completed_at": datetime.now().isoformat()})
        write_json(output / "queue_status.json", state)
    except BaseException as exc:
        state.update({"status": "failed", "error": repr(exc), "failed_at": datetime.now().isoformat()})
        write_json(output / "queue_status.json", state)
        raise
    finally:
        if qwen is not None and qwen.poll() is None:
            os.killpg(qwen.pid, signal.SIGTERM)
            try:
                qwen.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(qwen.pid, signal.SIGKILL)
                qwen.wait()


if __name__ == "__main__":
    main()
