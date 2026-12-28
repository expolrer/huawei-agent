"""Execute the sealed stationary controls after the existing exclusive GPU0 work."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import time

from queue_depth_grasp_arm_dynamics import LOCKS
from queue_depth_grasp_endpoint_probe import BASE, GPU_UUID, PY, ROOT, RUN, check_frozen, check_volume
from queue_depth_grasp_endpoint_probe import command, identity, quiescent, read, sha, write
from queue_depth_grasp_joint_velocity import HELPERS as COMMON, OUT as VELOCITY


RECOVERY=ROOT/"depth_grasp_pilot50_eval_import_recovery_v01"
HANDOFF=ROOT/"depth_grasp_pilot50_handoff_corrective_dit_v02"
NEXT=ROOT/"depth_grasp_pilot50_next_rows_dit_v02"
OUT=ROOT/"depth_grasp_pilot50_rear_idle_control_v02"
QUEUE=(RECOVERY,HANDOFF,NEXT)
SCRIPT="queue_depth_grasp_rear_idle.py"
HELPERS=(*COMMON,"queue_depth_grasp_joint_velocity.py")
OVERLAY=("evaluate_depth_grasp_rebuilt_scene.py","evaluate_depth_grasp_sequence.py","audit_depth_grasp_rear_contact.py",
         "audit_depth_grasp_row_progress.py","depth_grasp_rear_idle_control.py")


def worker():
    import fcntl

    def status(phase,**fields):
        write(OUT/"status.json",dict(pid=os.getpid(),phase=phase,**fields))

    def stopped():
        if not (OUT/"STOP").exists():
            return False
        status("not_started",reason="STOP before stationary control")
        return True

    try:
        deadline=time.monotonic()+30
        while not (OUT/"launch.json").is_file():
            if time.monotonic()>deadline:
                raise TimeoutError("Missing stationary control launch identity")
            time.sleep(.1)
        launch=read(OUT/"launch.json")
        if (launch["pid"]!=os.getpid() or launch["start_ticks"]!=identity(Path("/proc/self"))[1]
                or launch["owner_token_sha256"]!=sha(os.environ["FORCE_OWNER_TOKEN"].encode())
                or launch["gpu"]!=0 or launch["code_manifest_sha256"]!=sha((OUT/"code_hashes.json").read_bytes())):
            raise ValueError("Stationary control launch identity changed")
        deadline=time.monotonic()+48*3600
        while not stopped():
            pending=[path.name for path in QUEUE if not quiescent(path)]
            if not pending:
                break
            status("waiting_for_existing_gpu0_pipeline",pending=pending)
            if time.monotonic()>deadline:
                raise TimeoutError("Existing GPU0 work exceeded the 48-hour wait budget")
            time.sleep(10)
        else:
            return
        source=RECOVERY/"corrective_velocity_dit_v01/comparison"
        if not (source/"finished.json").is_file():
            status("not_started",reason="No sealed corrective velocity comparison")
            return
        from depth_grasp_rear_idle_control import cases
        plan=cases(source,BASE,VELOCITY/"fit",read(source/"protocol.json")["lanes"])
        if not plan["attempted_cases"]:
            status("not_started",reason="No qualifying same-start rear stock guard cases")
            return
        with ExitStack() as stack:
            for path in LOCKS:
                handle=stack.enter_context(path.open("rb"))
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if stopped():
                return
            check_volume(OUT)
            check_frozen(OUT/"code",read(OUT/"code_hashes.json"))
            if (os.environ.get("CUDA_VISIBLE_DEVICES")!="0"
                    or command("nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader")!=GPU_UUID
                    or command("nvidia-smi","-i","0","--query-compute-apps=pid","--format=csv,noheader")):
                raise RuntimeError("GPU0 was not exclusively available; no external task stopped")
            output=OUT/"controls"
            status("running_exact_start_stationary_controls",cases=len(plan["attempted_cases"]))
            env=dict(os.environ,XDG_CACHE_HOME=str(OUT/"tmp"),CUDA_CACHE_PATH=str(OUT/"tmp"))
            subprocess.run([str(PY),"-B","-u",str(OUT/"code/evaluate_depth_grasp_rebuilt_scene.py"),"--run",str(RUN),
                "--rebuilt",str(BASE),"--output",str(output),"--rear-idle-comparison",str(source),
                "--rear-idle-fit",str(VELOCITY/"fit")],env=env,cwd=OUT,timeout=7200,check=True)
            protocol=read(output/"protocol.json")
            summary=read(output/"summary.json")
            end=read(output/"finished.json")
            if (protocol["comparison_protocol_sha256"]!=plan["comparison_protocol_sha256"]
                    or protocol["finished_sha256"]!=plan["finished_sha256"]
                    or protocol["stationary_cases"]!=list(plan["attempted_cases"].values())
                    or len(summary)!=len(plan["attempted_cases"]) or end["columns"]!=len(summary)
                    or end["issued_policy_actions"] or end["training_records_written"] or end["promoted"]):
                raise ValueError("Stationary controls did not finish with the frozen source and coverage")
            status("finished",result=end)
    except Exception as exc:
        status("failed",reason=str(exc))
        raise


def stage(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline

    stage_pipeline(encoded,OUT,QUEUE,NEXT,SCRIPT,HELPERS,OVERLAY,
                   ("audit_depth_grasp_rollout_comparison.py","verify_depth_grasp_lane_evidence.py"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker",action="store_true")
    mode.add_argument("--deploy",action="store_true")
    if parser.parse_args().worker:
        worker()
    else:
        from queue_depth_grasp_joint_velocity import deploy_pipeline
        deploy_pipeline(SCRIPT,HELPERS,OVERLAY)
