"""Run the held-out observation probe after the existing exclusive simulator jobs."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import time

from queue_depth_grasp_arm_dynamics import LOCKS
from queue_depth_grasp_endpoint_probe import (BASE, GPU_UUID, PY, ROOT, RUN, check_frozen, check_volume,
    command, identity, quiescent, read, sha, write)
from queue_depth_grasp_joint_velocity import HELPERS as COMMON


QUEUE = tuple(ROOT/f"depth_grasp_pilot50_{n}" for n in (
    "gripper_transition_dit_v01", "timing_replacement_dit_v01", "pose_recovery_dit_v01",
    "opening_arm_supervision_dit_v02", "retirement_timing_probe_v01", "second_retirement_dit_v01", "confirmed_hold_dit_v01"))
PARENT, SOURCE = QUEUE[-1], QUEUE[0]/"comparison"
OUT = ROOT/"depth_grasp_pilot50_live_successor_probe_v01"
SCRIPT = "queue_depth_grasp_live_successor.py"
HELPERS = (*COMMON,"queue_depth_grasp_joint_velocity.py")
OVERLAY = ("align_depth_grasp_opening.py","probe_depth_grasp_live_successor.py")


def worker():
    import fcntl

    def status(phase,**kw):
        write(OUT/"status.json",dict(pid=os.getpid(),phase=phase,**kw))

    def stopped():
        if (OUT/"STOP").exists():
            status("not_started",reason="STOP requested before replay")
            return True
        return False

    try:
        from depth_grasp_target_anchor import digest
        from probe_depth_grasp_live_successor import plan
        deadline=time.monotonic()+30
        while not (OUT/"launch.json").is_file():
            if time.monotonic()>deadline:
                raise TimeoutError("Missing probe launch receipt")
            time.sleep(.1)
        l=read(OUT/"launch.json")
        if (l["pid"]!=os.getpid() or l["start_ticks"]!=identity(Path("/proc/self"))[1] or l["gpu"]!=0
                or l["owner_token_sha256"]!=sha(os.environ["FORCE_OWNER_TOKEN"].encode())
                or l["code_manifest_sha256"]!=digest(OUT/"code_hashes.json")):
            raise ValueError("Live successor probe launch identity changed")
        deadline=time.monotonic()+48*3600
        while not stopped():
            pending=[p.name for p in QUEUE if not quiescent(p)]
            if not pending:
                break
            status("waiting_for_existing_gpu0_pipeline",pending=pending)
            if time.monotonic()>deadline:
                raise TimeoutError("Existing jobs exceeded the 48-hour wait budget")
            time.sleep(10)
        else:
            return
        selected=plan(BASE,SOURCE)
        if not selected["terminal_source"] or selected["checkpoint_sha256"]!="e07fa12e3f557d6f0720b5b5b45f7ba8fdebf23bf078ca45c9585f01cfaddbba":
            raise ValueError("The original fixed comparison is not sealed or changed")
        with ExitStack() as stack:
            for path in LOCKS:
                fcntl.flock(stack.enter_context(path.open("rb")),fcntl.LOCK_EX|fcntl.LOCK_NB)
            if stopped():
                return
            check_volume(OUT)
            check_frozen(OUT/"code",read(OUT/"code_hashes.json"))
            if (os.environ.get("CUDA_VISIBLE_DEVICES")!="0"
                    or command("nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader")!=GPU_UUID
                    or command("nvidia-smi","-i","0","--query-compute-apps=pid","--format=csv,noheader")):
                raise RuntimeError("GPU0 not exclusively available; no process interrupted")
            output=OUT/"probe"
            env=dict(os.environ,XDG_CACHE_HOME=str(OUT/"tmp"),CUDA_CACHE_PATH=str(OUT/"tmp"))
            status("replaying_only_archived_guarded_prefixes",cases=len(selected["cases"]))
            subprocess.run([str(PY),"-B","-u",str(OUT/"code/align_depth_grasp_opening.py"),"--run",str(RUN),
                "--rebuilt",str(BASE),"--output",str(output),"--live-successor-comparison",str(SOURCE)],
                cwd=OUT,env=env,check=True,timeout=1800)
            summary,end=read(output/"summary.json"),read(output/"finished.json")
            if ([x["sku"] for x in summary]!=[x["sku"] for x in selected["cases"]]
                    or end["summary_sha256"]!=digest(output/"summary.json")
                    or end["verified"]!=sum(x["accepted"] for x in summary)
                    or end["training_records_written"] or end["successor_steps_executed"] or end["promoted"]
                    or any(output.rglob("*.npz"))):
                raise ValueError("Observation probe receipt differs or attempted to export training data")
            status("finished",result=end)
    except Exception as exc:
        status("failed",reason=str(exc))
        raise


def stage(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline
    stage_pipeline(encoded,OUT,QUEUE,PARENT,SCRIPT,HELPERS,OVERLAY,(
        "depth_grasp_next_row_context.py","evaluate_depth_grasp_sequence.py","train_depth_grasp_rebuilt_dit.py"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--deploy",action="store_true")
    mode.add_argument("--worker",action="store_true")
    if parser.parse_args().worker:
        worker()
    else:
        from queue_depth_grasp_joint_velocity import deploy_pipeline
        deploy_pipeline(SCRIPT,HELPERS,OVERLAY)
