"""Retrain on the same certified examples with balanced closure-transition supervision."""

import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path
import subprocess
import time

from queue_depth_grasp_arm_dynamics import LOCKS
from queue_depth_grasp_endpoint_probe import BASE, GPU_UUID, PY, ROOT, RUN, check_frozen, check_volume
from queue_depth_grasp_endpoint_probe import command, identity, quiescent, read, sha, write
from queue_depth_grasp_joint_velocity import HELPERS as COMMON


RECOVERY=ROOT/"depth_grasp_pilot50_eval_import_recovery_v01"
HANDOFF=ROOT/"depth_grasp_pilot50_handoff_corrective_dit_v02"
NEXT=ROOT/"depth_grasp_pilot50_next_rows_dit_v02"
IDLE=ROOT/"depth_grasp_pilot50_rear_idle_control_v02"
EARLY=ROOT/"depth_grasp_pilot50_corrective_relative_dit_v03"
LATE=ROOT/"depth_grasp_pilot50_late_corrective_dit_v01"
OPENING=ROOT/"depth_grasp_pilot50_opening_aligned_dit_v01/aligned"
OUT=ROOT/"depth_grasp_pilot50_gripper_transition_dit_v01"
QUEUE=(RECOVERY,HANDOFF,NEXT,IDLE)
SCRIPT="queue_depth_grasp_transition_supervision.py"
HELPERS=(*COMMON,"queue_depth_grasp_joint_velocity.py")
OVERLAY=("train_depth_grasp_rebuilt_dit.py","evaluate_depth_grasp_rebuilt_scene.py",
         "depth_grasp_transition_supervision.py")


def worker(*, out=OUT, queue=QUEUE, opening_arm=False, approach_launch=False):
    import fcntl
    from audit_depth_grasp_rollout_comparison import audit
    from audit_depth_grasp_version_pairs import version_pairs
    from depth_grasp_target_anchor import digest

    if opening_arm and approach_launch:
        raise ValueError("Use an isolated arm supervision objective")
    if approach_launch:
        from depth_grasp_approach_launch import COEFFICIENT, APPROACH_LAUNCH_SUPERVISION as supervision, sources
        from align_depth_grasp_opening import read_aligned
        from depth_grasp_corrective_view import read_recovery_views
        from train_depth_grasp_rebuilt_dit import split
        metric,flag,mode="approach_launch_weight","--approach-launch-supervision","approach_launch"
        reference_fit=LATE/"fit"
        source=RECOVERY/"late_corrective_dit_v01/comparison"
        late_capture=LATE/"capture"
    elif opening_arm:
        from depth_grasp_opening_supervision import COEFFICIENT, OPENING_ARM_SUPERVISION as supervision, verify_receipt
        from align_depth_grasp_opening import read_aligned
        from depth_grasp_corrective_view import read_recovery_views
        from train_depth_grasp_rebuilt_dit import split
        metric,flag,mode="opening_arm_weight","--opening-arm-supervision","opening_arm"
        expected_weight=468
        reference_fit=HANDOFF/"fit"
        source=HANDOFF/"comparison"
        late_capture=HANDOFF/"capture"
    else:
        from depth_grasp_transition_supervision import COEFFICIENT, TRANSITION_SUPERVISION as supervision
        metric,flag,mode="transition_gripper_targets","--gripper-transition-supervision","gripper_transition"
        expected_weight=6696
        reference_fit=LATE/"fit"
        source=RECOVERY/"late_corrective_dit_v01/comparison"
        late_capture=LATE/"capture"

    def status(phase,**fields):
        write(out/"status.json",dict(pid=os.getpid(),phase=phase,**fields))

    def stopped():
        if not (out/"STOP").exists():
            return False
        status("not_started",reason="STOP before the next independent stage")
        return True

    def run(script,*args):
        check_volume(out)
        check_frozen(out/"code",read(out/"code_hashes.json"))
        if (os.environ.get("CUDA_VISIBLE_DEVICES")!="0"
                or command("nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader")!=GPU_UUID
                or command("nvidia-smi","-i","0","--query-compute-apps=pid","--format=csv,noheader")):
            raise RuntimeError("GPU0 is not exclusively available; no processes stopped")
        env=dict(os.environ,XDG_CACHE_HOME=str(out/"tmp"),CUDA_CACHE_PATH=str(out/"tmp"))
        subprocess.run([str(PY),"-B","-u",str(out/"code"/script),"--run",str(RUN),"--rebuilt",str(BASE),
            "--aligned",str(OPENING),"--corrective",str(EARLY/"capture"),"--late-corrective",str(late_capture),
            flag,*args],env=env,cwd=out,check=True,timeout=21600)

    try:
        deadline=time.monotonic()+30
        while not (out/"launch.json").is_file():
            if time.monotonic()>deadline:
                raise TimeoutError("Missing transition-training launch identity")
            time.sleep(.1)
        launch=read(out/"launch.json")
        if (launch["pid"]!=os.getpid() or launch["start_ticks"]!=identity(Path("/proc/self"))[1]
                or launch["owner_token_sha256"]!=sha(os.environ["FORCE_OWNER_TOKEN"].encode())
                or launch["gpu"]!=0 or launch["code_manifest_sha256"]!=digest(out/"code_hashes.json")):
            raise ValueError("Transition-training launch identity changed")
        deadline=time.monotonic()+48*3600
        while not stopped():
            pending=[q.name for q in queue if not quiescent(q)]
            if not pending:
                break
            status("waiting_for_existing_gpu0_pipeline",pending=pending)
            if time.monotonic()>deadline:
                raise TimeoutError("Existing exclusive GPU0 tasks exceeded the wait budget")
            time.sleep(10)
        else:
            return
        base=audit(source,fit=reference_fit)
        if not base["terminal"]:
            raise ValueError("No sealed late-corrective reference")
        for previous in (queue if opening_arm or approach_launch else (HANDOFF,NEXT)):
            finish=previous/"comparison/finished.json"
            if finish.is_file() and read(finish).get("learned_passes")==36:
                if audit(finish.parent,fit=previous/"fit")["counts"].get("learned_full_pass")==36:
                    status("not_started",reason="An existing independently checked baseline passed all columns")
                    return
        locked=read(reference_fit/"protocol.json")
        original=read(reference_fit/"finished.json")
        if len(locked["training_episode_ids"])!=93 or original["epochs"]!=16:
            raise ValueError("Late-corrective control cohort or epoch count changed")
        if opening_arm or approach_launch:
            _,records,held=split(RUN,BASE)
            aligned,view=read_aligned(BASE,records,OPENING)
            extra,early,late=read_recovery_views(BASE,aligned,held,EARLY/"capture",late_capture)
            if (len(aligned)!=39 or len(extra)!=54 or len(held)!=9
                    or locked["training_episode_ids"]!=[r["job"]["id"] for r in aligned+extra]
                    or locked["validation_episode_ids"]!=[r["job"]["id"] for r in held]
                    or locked["aligned_training_view_sha256"]!=view
                    or locked["corrective_training_view_sha256"]!=early
                    or locked["late_corrective_training_view_sha256"]!=late):
                raise ValueError("Original opening and corrective cohort do not match the sealed reference")
        if approach_launch:
            if base["checked_weight_sha256"]!="2cf9cc0c6961938351bcbca44f43c561cba8e091ff1a30c1c72ba5a3dd6d8592":
                raise ValueError("Approach launch needs the exact frozen late corrective control")
            launch_sources,_=sources(aligned+extra)
            expected_weight=sum(row["selected_control_ticks"] for row in launch_sources)
        with ExitStack() as stack:
            for path in LOCKS:
                fcntl.flock(stack.enter_context(path.open("rb")),fcntl.LOCK_EX|fcntl.LOCK_NB)
            if stopped():
                return
            fit=out/"fit"
            status("training_verified_approach_launch" if approach_launch else
                   "training_verified_opening_arm" if opening_arm else "training_balanced_gripper_transitions",
                   train_episodes=93,supervision_mass=expected_weight)
            run("train_depth_grasp_rebuilt_dit.py","--residual-arm","--output",str(fit))
            p,f,metrics=(read(fit/name) for name in ("protocol.json","finished.json","metrics.json"))
            same=("training_episode_ids","validation_episode_ids","rebuilt_manifest_sha256",
                  "aligned_training_view_sha256","corrective_training_view_sha256","late_corrective_training_view_sha256",
                  "executed_supervision_steps","action_encoding","normalization_train_only")
            if (any(locked[k]!=p[k] for k in same) or p[f"{mode}_supervision"]!=supervision
                    or p[f"{mode}_loss_coefficient"]!=COEFFICIENT or f["epochs"]!=original["epochs"]
                    or f["optimizer_updates"]!=original["optimizer_updates"] or f["promoted"]
                    or f["candidate_sha256"]!=digest(fit/"latest.pt") or len(metrics)!=16
                    or any(not math.isclose(epoch["train"].get(metric,-1),expected_weight,
                                            rel_tol=0.,abs_tol=.001 if opening_arm or approach_launch else 0.) for epoch in metrics)):
                raise ValueError("Auxiliary training did not preserve its approved cohort or label coverage")
            if opening_arm:
                receipt=fit/"opening_arm_sources.json"
                verify_receipt(read(receipt),aligned)
                if view!=p["aligned_training_view_sha256"] or digest(receipt)!=p["opening_arm_sources_sha256"]:
                    raise ValueError("Opening labels no longer match the checksum-bound original examples")
            if approach_launch:
                receipt=fit/"approach_launch_sources.json"
                if read(receipt)!=launch_sources or p["approach_launch_sources_sha256"]!=digest(receipt):
                    raise ValueError("Approach launch receipt differs from the independently checked source windows")
            if stopped():
                return
            dest=out/"comparison"
            status("validating_unchanged_36_column_benchmark",weight=f["candidate_sha256"])
            run("evaluate_depth_grasp_rebuilt_scene.py","--output",str(dest),"--prefix-dit",str(fit))
            result=audit(dest,fit=fit)
            if not result["terminal"] or result["checked_weight_sha256"]!=f["candidate_sha256"]:
                raise ValueError("Transition comparison did not finish with the expected checkpoint")
            write(out/"same_start_comparison.json",version_pairs(source,dest,old_fit=reference_fit))
            status("finished",comparison=read(dest/"finished.json"))
    except Exception as exc:
        status("failed",reason=str(exc))
        raise


def stage(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline

    stage_pipeline(encoded,OUT,QUEUE,IDLE,SCRIPT,HELPERS,OVERLAY,
                   ("audit_depth_grasp_rollout_comparison.py","audit_depth_grasp_version_pairs.py"))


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
