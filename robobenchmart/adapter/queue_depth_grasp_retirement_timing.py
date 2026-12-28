"""Run the post-retirement timing probe after the exclusive GPU0 sequence."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import time

from queue_depth_grasp_arm_dynamics import LOCKS
from queue_depth_grasp_endpoint_probe import (BASE, GPU_UUID, PY, ROOT, RUN, check_frozen,
    check_volume, command, identity, quiescent, read, sha, write)
from queue_depth_grasp_joint_velocity import HELPERS as SHARED_HELPERS


QUEUE=tuple(ROOT/("depth_grasp_pilot50_"+name) for name in (
    "eval_import_recovery_v01","handoff_corrective_dit_v02","next_rows_dit_v02","rear_idle_control_v02",
    "gripper_transition_dit_v01","timing_replacement_dit_v01","pose_recovery_dit_v01",
    "opening_arm_supervision_dit_v02"))
PARENT=QUEUE[-1]
VIEW=QUEUE[2]/"capture"
OUT=ROOT/"depth_grasp_pilot50_retirement_timing_probe_v01"
RETRY_OUT=ROOT/"depth_grasp_pilot50_retirement_timing_probe_v02"
RETRY_QUEUE=(*QUEUE,OUT,*(ROOT/("depth_grasp_pilot50_"+name) for name in (
    "second_retirement_dit_v01","confirmed_hold_dit_v01","live_successor_probe_v01","approach_launch_dit_v01")))
SCRIPT="queue_depth_grasp_retirement_timing.py"
HELPERS=(*SHARED_HELPERS,"queue_depth_grasp_joint_velocity.py")
OVERLAY=("align_depth_grasp_opening.py","collect_depth_grasp_uninterrupted.py",
         "audit_depth_grasp_retirement_timing.py","probe_depth_grasp_retirement_timing.py")


def require_retry_source(old,selected):
    """Allow a single isolated retry of the exact no-action setup failure."""
    probe=old/"probe"
    paths={name:probe/name for name in ("protocol.json","summary.json")}
    if (probe/"finished.json").exists() or not quiescent(old) or read(old/"status.json")["phase"]!="failed":
        raise ValueError("Retry needs a quiescent failed predecessor without a completed probe")
    protocol=read(paths["protocol.json"])
    protocol.pop("seed")
    rows=read(paths["summary.json"])
    if (protocol!=selected or len(rows)!=1 or [r["candidate"] for r in rows]!=selected["candidates"]
            or rows[0].get("accepted") is not False or rows[0].get("rejected_at")!="reference"
            or rows[0].get("replays")!={"reference":{}}
            or rows[0].get("infrastructure_error")!="'ReplayCapture' object has no attribute 'trace'"):
        raise ValueError("Retry cannot change the original candidate or repeat a physical rejection")
    return {name:sha(path.read_bytes()) for name,path in paths.items()}


def worker(out=OUT):
    import fcntl

    if out not in (OUT,RETRY_OUT):
        raise ValueError("Unexpected frozen retirement timing output")
    retry=out==RETRY_OUT
    queue=RETRY_QUEUE if retry else QUEUE

    def status(phase,**fields):
        write(out/"status.json",dict(pid=os.getpid(),phase=phase,**fields))

    def stopped():
        if not (out/"STOP").exists():
            return False
        status("not_started",reason="STOP requested before physical replay")
        return True

    try:
        from audit_depth_grasp_rollout_comparison import audit
        from depth_grasp_target_anchor import digest
        from probe_depth_grasp_retirement_timing import plan

        deadline=time.monotonic()+30
        while not (out/"launch.json").is_file():
            if time.monotonic()>deadline:
                raise TimeoutError("Missing retirement timing launch receipt")
            time.sleep(.1)
        l=read(out/"launch.json")
        if (l["pid"]!=os.getpid() or l["start_ticks"]!=identity(Path("/proc/self"))[1] or l["gpu"]!=0
                or l["owner_token_sha256"]!=sha(os.environ["FORCE_OWNER_TOKEN"].encode())
                or l["code_manifest_sha256"]!=digest(out/"code_hashes.json")):
            raise ValueError("Retirement timing launch identity changed")
        deadline=time.monotonic()+48*3600
        while not stopped():
            pending=[p.name for p in queue if not quiescent(p)]
            if not pending:
                break
            status("waiting_for_existing_gpu0_pipeline",pending=pending)
            if time.monotonic()>deadline:
                raise TimeoutError("Existing GPU0 tasks exceeded the wait budget")
            time.sleep(10)
        else:
            return
        for q in queue:
            comp=q/"comparison"
            done=comp/"finished.json"
            if done.is_file() and read(done).get("learned_passes")==36:
                proved=audit(comp,fit=q/"fit")
                if proved["terminal"] and proved["counts"].get("learned_full_pass")==36:
                    status("not_started",reason="An independent candidate passed all 36 columns")
                    return
        check_volume(out)
        selected=plan(BASE,VIEW)
        if not selected["candidates"]:
            status("not_started",reason="No accepted live successor has a valid stationary timing window")
            return
        with ExitStack() as stack:
            for lock in LOCKS:
                fcntl.flock(stack.enter_context(lock.open("rb")),fcntl.LOCK_EX|fcntl.LOCK_NB)
            if stopped():
                return
            check_volume(out)
            check_frozen(out/"code",read(out/"code_hashes.json"))
            if (os.environ.get("CUDA_VISIBLE_DEVICES")!="0"
                    or command("nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader")!=GPU_UUID
                    or command("nvidia-smi","-i","0","--query-compute-apps=pid","--format=csv,noheader")):
                raise RuntimeError("GPU0 is not exclusively available; no process interrupted")
            output=out/"probe"
            if retry:
                if output.exists() or (out/"retry_source.json").exists():
                    raise ValueError("The isolated retry has already been attempted")
                write(out/"retry_source.json",dict(old_probe=str(OUT),hashes=require_retry_source(OUT,selected)))
            status("replaying_unchanged_and_retimed_retirement",candidates=len(selected["candidates"]))
            env=dict(os.environ,XDG_CACHE_HOME=str(out/"tmp"),CUDA_CACHE_PATH=str(out/"tmp"))
            subprocess.run([str(PY),"-B","-u",str(out/"code/align_depth_grasp_opening.py"),
                "--run",str(RUN),"--rebuilt",str(BASE),"--output",str(output),
                "--retirement-timing-source",str(VIEW)],cwd=out,env=env,check=True,timeout=1800)
            receipt=read(output/"finished.json")
            summary=read(output/"summary.json")
            bound=read(output/"protocol.json"); bound.pop("seed")
            if (bound!=selected or [x["candidate"] for x in summary]!=selected["candidates"]
                    or receipt["attempted"]!=len(summary) or receipt["verified"]!=sum(x["accepted"] for x in summary)
                    or receipt["protocol_sha256"]!=digest(output/"protocol.json")
                    or receipt["summary_sha256"]!=digest(output/"summary.json")
                    or receipt["training_records_written"]!=0 or receipt["promoted"] or any(output.rglob("*.npz"))):
                raise ValueError("Retirement timing receipt changed or produced unauthorized training data")
            status("finished",probe=receipt)
    except Exception as exc:
        status("failed",reason=str(exc))
        raise


def stage(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline

    stage_pipeline(encoded,OUT,QUEUE,PARENT,SCRIPT,HELPERS,OVERLAY,
        ("audit_depth_grasp_rollout_comparison.py","capture_depth_grasp_next_rows.py",
         "capture_depth_grasp_timing_view.py","depth_grasp_early_close.py"))


def stage_retry(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline

    stage_pipeline(encoded,RETRY_OUT,RETRY_QUEUE,OUT,SCRIPT,(),("probe_depth_grasp_retirement_timing.py",),
        ("align_depth_grasp_opening.py","audit_depth_grasp_retirement_timing.py",
         "collect_depth_grasp_uninterrupted.py","evaluate_depth_grasp_sequence.py"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--deploy",action="store_true")
    mode.add_argument("--worker",action="store_true")
    if parser.parse_args().worker:
        worker(Path.cwd())
    else:
        from queue_depth_grasp_joint_velocity import deploy_pipeline

        deploy_pipeline(SCRIPT,HELPERS,OVERLAY)
