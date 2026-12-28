"""Reevaluate immutable controllers after a human rejected a dropping grasp clip."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from export_verified_success_video import export


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "evaluations/slam_full_only_20261028"
SHA = {
    "scratch": "460f57da84c84155c832936a766252302af0490ce93e3c7ca13cb6e32ec80b5b",
    "warm": "a4fc6269afbacb921c289ce4fef8653439d8a7d42e2fa888a5858a2a80901622",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "data/after_contact_collection.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = ROOT / "data/slam_75/split_manifest.json"
    data = json.loads(manifest.read_text())
    seeds = [int(row["seed"]) for row in data["validation"]["episodes"]]
    train = {int(row["seed"]) for row in data["train"]["episodes"]}
    if len(set(seeds)) != 50 or train.intersection(seeds):
        raise ValueError("Require 50 disjoint held-out seeds")
    checkpoints = {variant: ROOT / f"outputs/training_pauses/20261024_214321/{variant}/checkpoint.ckpt"
                   for variant in SHA}
    for variant, path in checkpoints.items():
        if digest(path) != SHA[variant]:
            raise ValueError(f"Checkpoint changed: {variant}")
    protocol = {
        "item": "slam", "mask_mode": "oracle", "gpu": 1,
        "checkpoints": {v: {"path": str(p), "sha256": SHA[v]} for v, p in checkpoints.items()},
        "seeds": seeds, "manifest_sha256": digest(manifest), "horizon": 500,
        "acceptance": "Same target grasped, lifted, placed in basket and released; environment success, body-lock and every-visible-frame mask audit must pass",
        "rejected_example": "scratch oracle seed240005: human reports slipped/dropped after brief lift",
        "purpose": "Early-stopped full-success video search; not an unbiased 50-seed success rate",
        "automatic_pipeline": False, "official_score": False, "training_launch_permitted": False,
        "code_sha256": {name: digest(ROOT / name) for name in
                        ("eval_fixed_arm.py", "run_fetch_eval.sh", "verified_video_metrics.py")},
    }
    protocol_path = OUTPUT / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Refuse to change an existing protocol")
    write(protocol_path, protocol)
    state = {"status": "starting", "pid": os.getpid(), "started_at": time.time(), "groups": {}}
    write(OUTPUT / "status.json", state)
    try:
        for variant, checkpoint in checkpoints.items():
            inventory = subprocess.check_output([
                "nvidia-smi", "-i", "1", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True)
            if any(line.strip().isdigit() for line in inventory.splitlines()):
                raise RuntimeError("GPU1 has an existing compute process; do not share/preempt")
            group = OUTPUT / f"{variant}_slam_oracle50"
            group.mkdir(exist_ok=True)
            state.update(status="evaluating", active=variant)
            write(OUTPUT / "status.json", state)
            env = os.environ.copy()
            env.update(
                FETCH_EVAL_ENV_ID="PickToBasketContSlamEnv",
                FETCH_EVAL_SCENE_DIR=str(Path.home() / "robot/RoboBenchMart/demo_envs/test_unseen_items_pick_to_basket_validation"),
                FETCH_EVAL_SEEDS_JSON=str(ROOT / "data/ood_8scenes_248seeds.json"),
                FETCH_EVAL_NO_DEBUG_SEED="1", FETCH_POLICY_PORT="19089",
                FETCH_TASK_PROMPT="Pick up the SLAM luncheon meat can from the shelf and place it in the basket.",
                FETCH_POLICY_DETERMINISTIC_ACTIONS="1", FETCH_EVAL_AUDIT_TARGETS="1",
                FETCH_EVAL_FAIL_FAST="1", FETCH_EVAL_VERIFIED_VIDEO="1",
                FETCH_EVAL_REQUIRE_FULL_SUCCESS="1", XFORMERS_DISABLED="1",
                FETCH_GROUNDING_V3_CATALOG=str(ROOT / "assets/remaining_items_catalog_20261027"),
                FETCH_GROUNDING_V3_ITEM="slam")
            with (group / "launch.log").open("a") as log:
                subprocess.run(["bash", str(ROOT / "run_fetch_eval.sh"), "oracle", "50", "1",
                                str(checkpoint), str(group), str(manifest)], env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            rows = [json.loads(line) for line in (group / "results_oracle.jsonl").read_text().splitlines() if line]
            successes = [row for row in rows if row.get("verified_full_success") is True]
            exports = []
            for result in successes:
                path = export(group, int(result["seed"]), "oracle", "slam", variant,
                              OUTPUT / "verified_success_videos")
                metadata = json.loads(path.read_text())
                metadata["checkpoint"] = protocol["checkpoints"][variant]
                metadata["human_review"] = {"status": "pending", "required": "Check entire rollout for drops and actual basket release"}
                write(path, metadata)
                exports.append(str(path))
            state["groups"][variant] = {"completed": len(rows), "verified_full_successes": len(successes),
                                        "exports": exports, "temporary_lifts_not_accepted": True}
            write(OUTPUT / "status.json", state)
        state.update(status="complete", active=None, finished_at=time.time())
        write(OUTPUT / "status.json", state)
    except Exception as exc:
        state.update(status="failed", error=repr(exc), finished_at=time.time())
        write(OUTPUT / "status.json", state)
        raise


if __name__ == "__main__":
    main()
