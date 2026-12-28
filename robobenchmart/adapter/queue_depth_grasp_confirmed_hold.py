"""Train and evaluate the confirmed-hold loss on the frozen 95-episode cohort."""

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


QUEUE = tuple(ROOT/f"depth_grasp_pilot50_{name}" for name in (
    "eval_import_recovery_v01", "handoff_corrective_dit_v02", "next_rows_dit_v02", "rear_idle_control_v02",
    "gripper_transition_dit_v01", "timing_replacement_dit_v01", "pose_recovery_dit_v01",
    "opening_arm_supervision_dit_v02", "retirement_timing_probe_v01", "second_retirement_dit_v01"))
PARENT, REFERENCE = QUEUE[-1], QUEUE[2]
OUT = ROOT/"depth_grasp_pilot50_confirmed_hold_dit_v01"
SCRIPT = "queue_depth_grasp_confirmed_hold.py"
HELPERS = (*COMMON,"queue_depth_grasp_joint_velocity.py")
OVERLAY = ("depth_grasp_confirmed_hold_supervision.py","depth_grasp_opening_supervision.py",
           "train_depth_grasp_rebuilt_dit.py","evaluate_depth_grasp_rebuilt_scene.py")


def worker():
    import fcntl

    def status(phase,**fields):
        write(OUT/"status.json",dict(pid=os.getpid(),phase=phase,**fields))

    def stopped():
        if (OUT/"STOP").exists():
            status("not_started",reason="STOP requested before an independent stage")
            return True
        return False

    def run(script,*args):
        check_volume(OUT)
        check_frozen(OUT/"code",read(OUT/"code_hashes.json"))
        if (os.environ.get("CUDA_VISIBLE_DEVICES")!="0"
                or command("nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader")!=GPU_UUID
                or command("nvidia-smi","-i","0","--query-compute-apps=pid","--format=csv,noheader")):
            raise RuntimeError("GPU0 is not exclusively available; no process interrupted")
        env=dict(os.environ,XDG_CACHE_HOME=str(OUT/"tmp"),CUDA_CACHE_PATH=str(OUT/"tmp"))
        subprocess.run([str(PY),"-B","-u",str(OUT/"code"/script),"--run",str(RUN),"--rebuilt",str(BASE),*args],
                       cwd=OUT,env=env,check=True,timeout=21600)

    try:
        from audit_depth_grasp_rollout_comparison import audit
        from audit_depth_grasp_version_pairs import version_pairs
        from depth_grasp_target_anchor import digest
        from depth_grasp_confirmed_hold_supervision import CONFIRMED_HOLD_SUPERVISION
        deadline=time.monotonic()+30
        while not (OUT/"launch.json").is_file():
            if time.monotonic()>deadline:
                raise TimeoutError("Missing launch identity")
            time.sleep(.1)
        launch=read(OUT/"launch.json")
        if (launch["pid"]!=os.getpid() or launch["start_ticks"]!=identity(Path("/proc/self"))[1]
                or launch["gpu"]!=0 or launch["owner_token_sha256"]!=sha(os.environ["FORCE_OWNER_TOKEN"].encode())
                or launch["code_manifest_sha256"]!=digest(OUT/"code_hashes.json")):
            raise ValueError("Confirmed-hold launch identity changed")

        deadline=time.monotonic()+48*3600
        while not stopped():
            pending=[p.name for p in QUEUE if not quiescent(p)]
            if not pending:
                break
            status("waiting_for_existing_gpu0_pipeline",pending=pending)
            if time.monotonic()>deadline:
                raise TimeoutError("Waited 48 hours for the existing GPU0 jobs")
            time.sleep(10)
        else:
            return
        for root in QUEUE:
            comparison=root/"comparison"
            done=comparison/"finished.json"
            if done.is_file() and read(done).get("learned_passes")==36:
                result=audit(comparison,fit=root/"fit")
                if result["terminal"] and result["counts"].get("learned_full_pass",0)==36:
                    status("not_started",reason="A prior pure candidate passed the full benchmark")
                    return
        source,old_fit=REFERENCE/"comparison",REFERENCE/"fit"
        baseline=audit(source,fit=old_fit)
        old=read(old_fit/"protocol.json")
        if (not baseline["terminal"] or len(old["training_episode_ids"])!=95 or len(old["validation_episode_ids"])!=9
                or set(old["training_episode_ids"])&set(old["validation_episode_ids"])
                or baseline["checked_weight_sha256"]!="398ddf9471db09796ceec5ff79fdaa48971dafc276bc4c8a9883f7da1bc930fc"):
            raise ValueError("Confirmed hold requires the exact frozen first post-retirement fit")
        opts=["--aligned",str(ROOT/"depth_grasp_pilot50_opening_aligned_dit_v01/aligned"),
              "--corrective",str(ROOT/"depth_grasp_pilot50_corrective_relative_dit_v03/capture"),
              "--late-corrective",str(ROOT/"depth_grasp_pilot50_late_corrective_dit_v01/capture"),
              "--next-row-corrective",str(REFERENCE/"capture"),"--confirmed-hold-supervision"]

        with ExitStack() as stack:
            for lock in LOCKS:
                fcntl.flock(stack.enter_context(lock.open("rb")),fcntl.LOCK_EX|fcntl.LOCK_NB)
            if stopped():
                return
            fit=OUT/"fit"
            status("training_confirmed_hold_arm_on_unchanged_95_episode_cohort")
            run("train_depth_grasp_rebuilt_dit.py","--output",str(fit),"--residual-arm",*opts)
            proto,trained=read(fit/"protocol.json"),read(fit/"finished.json")
            metrics=read(fit/"metrics.json")
            keys=("training_episode_ids","validation_episode_ids","action_encoding","rebuilt_manifest_sha256",
                  "aligned_training_view_sha256","corrective_training_view_sha256","late_corrective_training_view_sha256",
                  "next_row_training_view_sha256","executed_supervision_steps")
            if (any(old[k]!=proto[k] for k in keys) or proto["confirmed_hold_supervision"]!=CONFIRMED_HOLD_SUPERVISION
                    or proto["confirmed_hold_sources_sha256"]!=digest(fit/"confirmed_hold_sources.json")
                    or trained["epochs"]!=16 or trained["optimizer_updates"]!=read(old_fit/"finished.json")["optimizer_updates"]
                    or trained["promoted"] or trained["candidate_sha256"]!=digest(fit/"latest.pt")
                    or [m["epoch"] for m in metrics]!=list(range(1,17))
                    or any(abs(m["train"]["confirmed_hold_weight"]-760)>1e-3 for m in metrics)):
                raise ValueError("Fit changed the locked cohort or omitted actual hold supervision")
            if stopped():
                return
            comparison=OUT/"comparison"
            status("validating_confirmed_hold_pure_policy_all_36",candidate=trained["candidate_sha256"])
            run("evaluate_depth_grasp_rebuilt_scene.py","--output",str(comparison),"--prefix-dit",str(fit),*opts)
            result=audit(comparison,fit=fit)
            if not result["terminal"] or result["checked_weight_sha256"]!=trained["candidate_sha256"]:
                raise ValueError("Exact candidate did not finish the original 36-column benchmark")
            write(OUT/"same_start_comparison.json",version_pairs(source,comparison,old_fit=old_fit))
            status("finished",comparison=read(comparison/"finished.json"))
    except Exception as exc:
        status("failed",reason=str(exc))
        raise


def stage(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline
    stage_pipeline(encoded,OUT,QUEUE,PARENT,SCRIPT,HELPERS,OVERLAY,(
        "capture_depth_grasp_next_rows.py","audit_depth_grasp_rollout_comparison.py","audit_depth_grasp_version_pairs.py"))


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
