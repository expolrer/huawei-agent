"""Execute and verify the original 36-column first-pick roster on both routes."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shutil
import subprocess
import sys
import time

from evaluate_depth_grasp_front_stop import trial_offsets
from evaluate_depth_grasp_lateral_spacing import MODEL_SHA, digest, read, save


ROOT = Path("/work/storage/depth")
PROJECT = Path("/work/robot/robobenchmart-dexgraspvla")
FROZEN_CODE = ROOT / "dit_sealed10_replay_tail_v01/code"
REBUILT = ROOT / "depth_grasp_pilot50_rebuilt_fixed_scene_v02/comparison"
GPU_LOCKS = PROJECT / "data/depth_grasp_pilot50_v03/evaluations"
PROJECT_LOCK = PROJECT / "data/after_contact_collection.lock"
ROUTES = ("dit", "vision")
REPEATS = 50
MAX_ATTEMPTS = 3
EXIT_MM = 17
EXIT_TICKS = 6


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def options(route, case):
    args = [
        "--methods", route, "--cases", case, "--trials", str(REPEATS),
        "--seed-policy", "archived", "--guide-front", "--retract-occupied-start",
        "--settle-extra-ticks", "110", "--observe-on-read",
    ]
    if route == "dit":
        args += ["--audit-dit"]
    if case == "lit":
        args += ["--guide-lit", "--low-guide"]

    return args


def campaign(root, source):
    rows = source["trials"]
    if len(rows) != 36 or source["status"]["passed"] != 36:
        raise ValueError("Expected the accepted original 36-column nominal roster")
    fields = ("case", "sku", "level", "column", "rollout_seed")
    inventory = [{key: row[key] for key in fields} for row in rows]
    if (len({row["case"] for row in inventory}) != 36
            or len({(row["level"], row["column"]) for row in inventory}) != 36
            or not all(re.fullmatch("[A-Za-z0-9]+", row["case"]) for row in inventory)):
        raise ValueError("Invalid or duplicate original shelf identities")
    offsets = trial_offsets(REPEATS)
    if len(set(offsets)) != REPEATS or max(map(abs, offsets)) > .002:
        raise ValueError("Invalid shared offset roster")
    jobs = [dict(row, method=method, options=options(method, row["case"]))
            for row in inventory for method in ROUTES]
    return dict(
        protocol="first_pick_rack_36x50_paired_v2", created_utc=now(),
        scope="first physical item in each original lane", slope_deg=10,
        checkpoint_sha256=MODEL_SHA, offsets_m=offsets, jobs=jobs,
        planned_trials=len(jobs) * REPEATS, minimum_exit_clearance_mm=EXIT_MM,
        exit_hold_ticks=EXIT_TICKS,
        source_sha256={p.name: digest(p) for p in sorted((root / "code").glob("*.py"))},
    )


def folder(root, job):
    return root / "jobs" / job["method"] / job["case"]


def grip_evidence(ticks):
    """Measure physical clearance and intentional acquisition independently on the same rollout."""
    closed_run = clear_run = 0
    acquired = physically_cleared = False
    for tick in ticks:
        event = tick.get("event") or {}
        held = tick["completed_guard_step"] and event.get("held", False)
        closed_run = closed_run + 1 if held and tick["command_gripper"] < -.5 else 0
        clear = held and not event["target_neighbor_contact"] and event["clearance_m"] >= EXIT_MM / 1000
        clear_run = clear_run + 1 if clear else 0
        acquired |= closed_run >= EXIT_TICKS
        physically_cleared |= clear_run >= EXIT_TICKS
    return acquired, physically_cleared


def evaluate_attempt(attempt, job, plan):
    """Credit only confirmed trials and leave invalid observations for a retry."""
    results_path = attempt / "results.json"
    if not results_path.is_file():
        return [], []
    requested = read(attempt / "request.json")["indices"]
    protocol = read(attempt / "protocol.json")
    if (protocol["selected"] != [job["case"]] or protocol["methods"] != [job["method"]]
            or protocol["trial_indices"] != requested
            or protocol["start_offsets_m"] != [plan["offsets_m"][i - 1] for i in requested]
            or protocol["checkpoint_sha256"] != plan["checkpoint_sha256"]
            or not protocol["collision_guards_enabled"] or protocol["shared_withdrawal"]):
        raise ValueError("Evaluator protocol differs from the campaign")
    if plan["protocol"] == "first_pick_rack_36x50_paired_v2":
        if (protocol["low_guide"] != (job["case"] == "lit") or protocol["guide_lit"] != (job["case"] == "lit")
                or not protocol["guided_front_dock"] or protocol["grip_latch"] or protocol["held_exit_extension"]
                or not protocol["retract_occupied_start"] or protocol["settle_extra_ticks"] != 110
                or protocol["seed_policy"] != "archived" or not protocol["observe_on_read"]
                or protocol["grippy_dock"]):
            raise ValueError("Fixture or execution settings differ from the paired v2 roster")
        if job["method"] == "dit" and not protocol.get("dit_requires_six_commanded_holds"):
            raise ValueError("Missing commanded grasp verification")
    trials = read(results_path)[job["case"]][job["method"]]
    if [row["trial"] for row in trials] != requested[:len(trials)]:
        raise ValueError("Attempt has out-of-order or unrequested trials")

    accepted, invalid = [], []
    for row in trials:
        if any(row[key] != job[key] for key in ("case", "sku", "level", "column", "method", "rollout_seed")):
            raise ValueError("Trial target or seed differs from the planned job")
        if row["initial_lateral_offset_m"] != plan["offsets_m"][row["trial"] - 1]:
            raise ValueError("Trial offset differs from the paired roster")
        if row.get("infrastructure_error"):
            invalid.append(dict(trial=row["trial"], reason=row["infrastructure_error"]))
            continue
        raw = (attempt / row["result"]).resolve(strict=True)
        if not raw.is_relative_to(attempt):
            raise ValueError("Trial points outside its attempt directory")
        result = read(raw)
        picks = result["picks"]
        pick = picks[0] if picks else {}
        trace = raw.with_name(pick["trace_file"]) if "trace_file" in pick else None
        clearance = None
        audited = job["method"] == "dit" and plan["protocol"] == "first_pick_rack_36x50_paired_v2"
        ticks = read(trace) if trace and (audited or row["held_clear"]) else []
        if audited:
            acquired, physically_cleared = grip_evidence(ticks)
            if row["held_clear"] and not (acquired and physically_cleared):
                raise ValueError("Missing commanded grasp or physical clearance evidence")
            row = dict(row, observed_physical_exit=physically_cleared, observed_commanded_hold=acquired)
        if row["held_clear"]:
            if trace is None or len(picks) != 1 or not pick["stable_grasp"] or not result["front_stop_only"]:
                raise ValueError("Successful trial lacks the recorded first-object physics")
            tail = ticks[-EXIT_TICKS:]
            if len(tail) != EXIT_TICKS or not all(
                    tick["event"]["held"] and not tick["event"]["target_neighbor_contact"]
                    and tick["event"]["clearance_m"] >= EXIT_MM / 1000 for tick in tail):
                raise ValueError("Successful trial failed the independent exit audit")
            clearance = min(tick["event"]["clearance_m"] for tick in tail) * 1000
        if audited:
            if row["policy_predictions"] != result["policy_audit"]["predictions"] or (row["held_clear"] and not row["policy_predictions"]):
                raise ValueError("Invalid model invocation count")
        stage = "passed"
        if not row["held_clear"]:
            if row.get("policy_predictions") == 0:
                stage = "before_inference"
            elif not row["front_ready"]:
                stage = "settle"
            elif row["stable_grasp"]:
                stage = "withdrawal"
            elif row["strong_close"]:
                stage = "physical_hold"
            else:
                stage = "approach"
        accepted.append(dict(row, source_attempt=attempt.name, stage=stage,
                             result_sha256=digest(raw), trace_sha256=digest(trace) if trace else None,
                             last_six_minimum_clearance_mm=clearance))
    return accepted, invalid


def verify_attempts(directory, job, plan):
    trials = {}
    failed = []
    for attempt in sorted(directory.glob("attempt_*")):
        if not (attempt / "request.json").is_file():
            continue
        try:
            measured, invalid = evaluate_attempt(attempt, job, plan)
            for row in measured:
                if row["trial"] in trials:
                    raise ValueError("Duplicate measured trial")
                trials[row["trial"]] = row
            failed.extend(dict(row, attempt=attempt.name) for row in invalid)
        except (ValueError, OSError, KeyError) as error:
            failed.append(dict(attempt=attempt.name, reason=str(error)))
    return trials, failed


def run_attempt(root, attempt, job, indices, gpu, lease_fd):
    attempt.mkdir()
    save(attempt / "request.json", dict(indices=indices, gpu=gpu, started_utc=now()))
    temp = attempt / "tmp"
    temp.mkdir()
    code = root / "code"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join(map(str, (code, FROZEN_CODE, PROJECT))), TMPDIR=str(temp),
               XDG_CACHE_HOME=str(temp), MPLCONFIGDIR=str(temp), PYTHONUNBUFFERED="1")
    cmd = [
        "flock", "-s", "-w", "3600", str(PROJECT_LOCK),
        "flock", "-w", "3600", str(GPU_LOCKS / f"replay_gpu{gpu}.lock"),
        "timeout", "--kill-after=45s", "220m",
        sys.executable, "-B", str(code / "evaluate_depth_grasp_front_stop.py"),
        "--output", str(attempt), "--rebuilt", str(REBUILT),
        *job["options"], "--trial-indices", *map(str, indices),
    ]
    with (attempt / "run.log").open("xb") as log:
        with subprocess.Popen(cmd, cwd=PROJECT, env=env, stdin=subprocess.DEVNULL,
                              stdout=log, stderr=subprocess.STDOUT, pass_fds=(lease_fd,)) as proc:
            save(attempt / "process.json", dict(pid=proc.pid, gpu=gpu))
            return_code = proc.wait()
    save(attempt / "exit.json", dict(return_code=return_code, finished_utc=now()))


def run_job(root, job, plan, gpu, lease_fd):
    directory = folder(root, job)
    directory.mkdir(parents=True, exist_ok=True)
    count = len(list(directory.glob("attempt_*")))
    while True:
        measured, invalid = verify_attempts(directory, job, plan)
        indices = [index for index in range(1, REPEATS + 1) if index not in measured]
        if not indices or count >= MAX_ATTEMPTS:
            state = "finished" if not indices else "incomplete"
            counts = dict(Counter(row["stage"] for row in measured.values()))
            save(directory / "verified.json", dict(
                state=state, planned=REPEATS, measured=len(measured),
                passed=counts.get("passed", 0), stages=counts, missing_indices=indices,
                infrastructure_notes=invalid, attempts=count,
                trials=[measured[index] for index in sorted(measured)],
            ))
            save(directory / "state.json", dict(state=state, gpu=gpu, updated_utc=now()))
            return
        save(directory / "state.json", dict(state="running", gpu=gpu, updated_utc=now()))
        while shutil.disk_usage(root).free < 1024**3:
            save(directory / "state.json", dict(state="waiting_for_disk", gpu=gpu, updated_utc=now()))
            time.sleep(60)
        save(directory / "state.json", dict(state="running", gpu=gpu, updated_utc=now()))
        count += 1
        run_attempt(root, directory / f"attempt_{count:02}", job, indices, gpu, lease_fd)


def worker(root, plan, pending, gpu, lease_fd):
    while True:
        try:
            job = pending.get_nowait()
        except Empty:
            return
        print(f"{now()} GPU {gpu} starts {job['method']}/{job['case']}", flush=True)
        run_job(root, job, plan, gpu, lease_fd)
        print(f"{now()} GPU {gpu} sealed {job['method']}/{job['case']}", flush=True)


def snapshot(root, plan, final=False):
    items = []
    for job in plan["jobs"]:
        directory = folder(root, job)
        receipt_path = directory / "verified.json"
        state_path = directory / "state.json"
        if receipt_path.is_file():
            verified = read(receipt_path)
            item = {key: verified[key] for key in ("state", "planned", "measured", "passed", "stages")}
            if job["method"] == "dit":
                item["before_inference"] = verified["stages"].get("before_inference", 0)
                item["observed_physical_exits"] = sum(row["observed_physical_exit"] for row in verified["trials"])
        else:
            rows = {}
            for path in sorted(directory.glob("attempt_*/results.json")):
                for row in read(path).get(job["case"], {}).get(job["method"], []):
                    if not row.get("infrastructure_error"):
                        rows[row["trial"]] = row
            state = read(state_path)["state"] if state_path.is_file() else "queued"
            item = dict(state=state, planned=REPEATS, measured=len(rows),
                        passed=sum(row["held_clear"] for row in rows.values()), stages={})
        items.append(dict(item, **{key: job[key] for key in ("method", "case", "sku", "level", "column")}))
    totals = {}
    for method in dict.fromkeys(job["method"] for job in plan["jobs"]):
        rows = [row for row in items if row["method"] == method]
        totals[method] = dict(planned=REPEATS * len(rows), measured=sum(row["measured"] for row in rows),
                              passed=sum(row["passed"] for row in rows),
                              completed_columns=sum(row["state"] == "finished" for row in rows),
                              all_passed_columns=sum(row["state"] == "finished" and row["passed"] == REPEATS for row in rows))
        if method == "dit" and plan["protocol"] == "first_pick_rack_36x50_paired_v2":
            sealed = [row for row in rows if "before_inference" in row]
            totals[method]["sealed_inference_trials"] = sum(row["measured"] - row["before_inference"] for row in sealed)
            totals[method]["sealed_inference_passed"] = sum(row["passed"] for row in sealed)
            totals[method]["sealed_observed_physical_exits"] = sum(row["observed_physical_exits"] for row in sealed)
    state = "running"
    if final:
        state = "finished" if all(row["state"] == "finished" for row in items) else "incomplete"
    report = dict(state=state, updated_utc=now(), planned=plan["planned_trials"], totals=totals, columns=items)
    save(root / "progress.json", report)
    if final:
        save(root / "final.json", report)
        fields = ("method", "case", "sku", "level", "column", "planned", "measured", "passed", "state")
        with (root / "results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if root.parent != ROOT or not root.name.startswith("front_stop_batch50_"):
        raise ValueError("Use a dedicated campaign output directory")
    with (root / "supervisor.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = root / "manifest.json"
        if plan_path.is_file():
            plan = read(plan_path)
        else:
            plan = campaign(root, read(root / "original_inventory.json"))
            save(plan_path, plan)
        if not all(digest(root / "code" / name) == sha for name, sha in plan["source_sha256"].items()):
            raise ValueError("Frozen campaign source changed")
        pending = Queue()
        for job in plan["jobs"]:
            if not (folder(root, job) / "verified.json").is_file():
                pending.put(job)
        snapshot(root, plan)
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(worker, root, plan, pending, gpu, lease.fileno()) for gpu in range(2)]
            while not all(task.done() for task in tasks):
                snapshot(root, plan)
                time.sleep(25)
            for task in tasks:
                task.result()
        snapshot(root, plan, final=True)


if __name__ == "__main__":
    main()
