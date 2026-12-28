"""Capture expert corrections at real off-trajectory precontact states and retrain."""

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
EARLY=ROOT/"depth_grasp_pilot50_corrective_relative_dit_v03"
LATE=ROOT/"depth_grasp_pilot50_late_corrective_dit_v01"
OPENING=ROOT/"depth_grasp_pilot50_opening_aligned_dit_v01/aligned"
TIMING=ROOT/"depth_grasp_pilot50_timing_replacement_dit_v01"
OUT=ROOT/"depth_grasp_pilot50_pose_recovery_dit_v01"
QUEUE=tuple(ROOT/("depth_grasp_pilot50_"+name) for name in (
    "eval_import_recovery_v01","handoff_corrective_dit_v02","next_rows_dit_v02","rear_idle_control_v02",
    "gripper_transition_dit_v01","timing_replacement_dit_v01"))
SCRIPT="queue_depth_grasp_pose_recovery.py"
HELPERS=(*COMMON,"queue_depth_grasp_joint_velocity.py")
OVERLAY=("audit_depth_grasp_late_recovery.py","audit_depth_grasp_pose_coverage.py","depth_grasp_recovery_prefix.py",
         "depth_grasp_corrective_view.py","capture_depth_grasp_recovery.py","align_depth_grasp_opening.py",
         "train_depth_grasp_rebuilt_dit.py","evaluate_depth_grasp_rebuilt_scene.py")


def worker():
    import fcntl
    from audit_depth_grasp_rollout_comparison import audit
    from audit_depth_grasp_version_pairs import version_pairs
    from align_depth_grasp_opening import read_aligned
    from depth_grasp_corrective_view import read_pose_view, read_recovery_views
    from depth_grasp_target_anchor import digest
    from train_depth_grasp_rebuilt_dit import split

    def status(phase,**fields):
        write(OUT/"status.json",dict(pid=os.getpid(),phase=phase,**fields))

    def stopped():
        if not (OUT/"STOP").exists():
            return False
        status("not_started",reason="STOP before the next independent stage")
        return True

    def run(script,*args):
        check_volume(OUT)
        check_frozen(OUT/"code",read(OUT/"code_hashes.json"))
        if (os.environ.get("CUDA_VISIBLE_DEVICES")!="0"
                or command("nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader")!=GPU_UUID
                or command("nvidia-smi","-i","0","--query-compute-apps=pid","--format=csv,noheader")):
            raise RuntimeError("GPU0 is not exclusively available; no processes interrupted")
        env=dict(os.environ,XDG_CACHE_HOME=str(OUT/"tmp"),CUDA_CACHE_PATH=str(OUT/"tmp"))
        subprocess.run([str(PY),"-B","-u",str(OUT/"code"/script),"--run",str(RUN),"--rebuilt",str(BASE),*args],
                       env=env,cwd=OUT,check=True,timeout=21600)

    try:
        deadline=time.monotonic()+30
        while not (OUT/"launch.json").is_file():
            if time.monotonic()>deadline:
                raise TimeoutError("Missing pose recovery launch identity")
            time.sleep(.1)
        launch=read(OUT/"launch.json")
        if (launch["pid"]!=os.getpid() or launch["start_ticks"]!=identity(Path("/proc/self"))[1]
                or launch["owner_token_sha256"]!=sha(os.environ["FORCE_OWNER_TOKEN"].encode())
                or launch["gpu"]!=0 or launch["code_manifest_sha256"]!=digest(OUT/"code_hashes.json")):
            raise ValueError("Pose recovery launch identity changed")
        deadline=time.monotonic()+48*3600
        while not stopped():
            pending=[x.name for x in QUEUE if not quiescent(x)]
            if not pending:
                break
            status("waiting_for_existing_gpu0_pipeline",pending=pending)
            if time.monotonic()>deadline:
                raise TimeoutError("Existing GPU0 tasks exceeded the wait budget")
            time.sleep(10)
        else:
            return
        for predecessor in QUEUE[1:]:
            finish=predecessor/"comparison/finished.json"
            if finish.is_file() and read(finish).get("learned_passes")==36:
                if audit(finish.parent,fit=predecessor/"fit")["counts"].get("learned_full_pass")==36:
                    status("not_started",reason="An independently audited predecessor passed all 36 columns")
                    return
        source=RECOVERY/"corrective_velocity_dit_v01/comparison"
        baseline=RECOVERY/"late_corrective_dit_v01/comparison"
        if not audit(source,fit=VELOCITY/"fit")["terminal"] or not audit(baseline,fit=LATE/"fit")["terminal"]:
            raise ValueError("Pose recovery requires both sealed rollout controls")
        _,records,val=split(RUN,BASE)
        aligned,opening_sha=read_aligned(BASE,records,OPENING)
        more,early_sha,late_sha=read_recovery_views(BASE,aligned,val,EARLY/"capture",LATE/"capture")
        old=aligned+more
        b=read(LATE/"fit/protocol.json")
        if (len(old)!=93 or b["training_episode_ids"]!=[r["job"]["id"] for r in old]
                or (opening_sha,early_sha,late_sha)!=(b["aligned_training_view_sha256"],
                    b["corrective_training_view_sha256"],b["late_corrective_training_view_sha256"])):
            raise ValueError("Historical corrective training labels changed")
        with ExitStack() as stack:
            for path in LOCKS:
                fcntl.flock(stack.enter_context(path.open("rb")),fcntl.LOCK_EX|fcntl.LOCK_NB)
            if stopped():
                return
            cap=OUT/"capture"
            status("capturing_expert_recovery_at_measured_off_path_poses")
            run("align_depth_grasp_opening.py","--output",str(cap),"--pose-comparison",str(source),
                "--pose-fit",str(VELOCITY/"fit"))
            seal=read(cap/"finished.json")
            if not seal["verified"]:
                status("not_started",reason="No full three-row recovery passed independent replay",capture=seal)
                return
            extra,view=read_pose_view(BASE,aligned,val,cap,old+val)
            if len(extra)!=seal["verified"]*3:
                raise ValueError("Pose view does not cover full verified lanes")
            if stopped():
                return
            fit=OUT/"fit"
            options=["--aligned",str(OPENING),"--corrective",str(EARLY/"capture"),
                     "--late-corrective",str(LATE/"capture"),"--pose-corrective",str(cap)]
            status("training_verified_pose_corrections",additional=len(extra),view=view)
            run("train_depth_grasp_rebuilt_dit.py","--residual-arm","--output",str(fit),*options)
            p,f=(read(fit/name) for name in ("protocol.json","finished.json"))
            keys=("validation_episode_ids","rebuilt_manifest_sha256","aligned_training_view_sha256",
                  "corrective_training_view_sha256","late_corrective_training_view_sha256",
                  "executed_supervision_steps","action_encoding","normalization_train_only")
            batches=(sum(r["frames"] for r in old+extra)+15)//16
            if (any(b[k]!=p[k] for k in keys) or p["pose_corrective_view_sha256"]!=view
                    or p["training_episode_ids"]!=[r["job"]["id"] for r in old+extra] or f["epochs"]!=16
                    or f["optimizer_updates"]!=16*batches or f["promoted"] or f["candidate_sha256"]!=digest(fit/"latest.pt")):
                raise ValueError("Checkpoint does not match the isolated physical correction view")
            if stopped():
                return
            comp=OUT/"comparison"
            status("validating_unchanged_36_column_benchmark",weight=f["candidate_sha256"])
            run("evaluate_depth_grasp_rebuilt_scene.py","--output",str(comp),"--prefix-dit",str(fit),*options)
            result=audit(comp,fit=fit)
            if not result["terminal"] or result["checked_weight_sha256"]!=f["candidate_sha256"]:
                raise ValueError("Incomplete physical comparison")
            write(OUT/"same_start_comparison.json",version_pairs(baseline,comp,old_fit=LATE/"fit"))
            status("finished",capture=seal,comparison=read(comp/"finished.json"))
    except Exception as exc:
        status("failed",reason=str(exc))
        raise


def stage(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline

    stage_pipeline(encoded,OUT,QUEUE,TIMING,SCRIPT,HELPERS,OVERLAY,
                   ("audit_depth_grasp_rollout_comparison.py","depth_grasp_recovery_handoff.py"))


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
