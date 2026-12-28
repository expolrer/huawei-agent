"""Recapture and independently replay before training on replacement timing data."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import time

from queue_depth_grasp_arm_dynamics import LOCKS
from queue_depth_grasp_endpoint_probe import BASE, GPU_UUID, PY, ROOT, RUN, check_frozen, check_volume
from queue_depth_grasp_endpoint_probe import command, identity, quiescent, read, sha, write
from queue_depth_grasp_joint_velocity import HELPERS as COMMON


OLD=ROOT/"depth_grasp_pilot50_relative_arm_dit_v01"
OPENING=ROOT/"depth_grasp_pilot50_opening_aligned_dit_v01/aligned"
TIMING=ROOT/"depth_grasp_pilot50_early_close_counterfactual_v01/comparison"
TRANSITION=ROOT/"depth_grasp_pilot50_gripper_transition_dit_v01"
HANDOFF=ROOT/"depth_grasp_pilot50_handoff_corrective_dit_v02"
NEXT=ROOT/"depth_grasp_pilot50_next_rows_dit_v02"
OUT=ROOT/"depth_grasp_pilot50_timing_replacement_dit_v01"
QUEUE=(ROOT/"depth_grasp_pilot50_eval_import_recovery_v01",HANDOFF,NEXT,
       ROOT/"depth_grasp_pilot50_rear_idle_control_v02",TRANSITION)
SCRIPT="queue_depth_grasp_timing_replacement.py"
HELPERS=(*COMMON,"queue_depth_grasp_joint_velocity.py")
OVERLAY=("align_depth_grasp_opening.py","capture_depth_grasp_timing_view.py","collect_depth_grasp_uninterrupted.py",
         "depth_grasp_early_close.py","train_depth_grasp_rebuilt_dit.py","evaluate_depth_grasp_rebuilt_scene.py")


def worker():
    import fcntl
    from audit_depth_grasp_rollout_comparison import audit
    from audit_depth_grasp_version_pairs import version_pairs
    from align_depth_grasp_opening import read_aligned
    from capture_depth_grasp_timing_view import read_view, sealed_candidates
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
            raise RuntimeError("GPU0 is not exclusively available; no external process stopped")
        env=dict(os.environ,XDG_CACHE_HOME=str(OUT/"tmp"),CUDA_CACHE_PATH=str(OUT/"tmp"))
        subprocess.run([str(PY),"-B","-u",str(OUT/"code"/script),"--run",str(RUN),"--rebuilt",str(BASE),*args],
                       env=env,cwd=OUT,check=True,timeout=21600)

    try:
        deadline=time.monotonic()+30
        while not (OUT/"launch.json").is_file():
            if time.monotonic()>deadline:
                raise TimeoutError("Missing timing replacement launch identity")
            time.sleep(.1)
        launch=read(OUT/"launch.json")
        if (launch["pid"]!=os.getpid() or launch["start_ticks"]!=identity(Path("/proc/self"))[1]
                or launch["owner_token_sha256"]!=sha(os.environ["FORCE_OWNER_TOKEN"].encode())
                or launch["gpu"]!=0 or launch["code_manifest_sha256"]!=digest(OUT/"code_hashes.json")):
            raise ValueError("Timing replacement launch identity changed")
        deadline=time.monotonic()+48*3600
        while not stopped():
            pending=[x.name for x in QUEUE if not quiescent(x)]
            if not pending:
                break
            status("waiting_for_existing_gpu0_pipeline",pending=pending)
            if time.monotonic()>deadline:
                raise TimeoutError("Existing GPU0 work exceeded the 48-hour wait budget")
            time.sleep(10)
        else:
            return
        for p in (HANDOFF,NEXT,TRANSITION):
            receipt=p/"comparison/finished.json"
            if receipt.is_file() and read(receipt).get("learned_passes")==36:
                if audit(receipt.parent,fit=p/"fit")["counts"].get("learned_full_pass")==36:
                    status("not_started",reason="An already verified baseline passed every column")
                    return
        ref=OLD/"comparison"
        checked=audit(ref,fit=OLD/"fit")
        source_plan=sealed_candidates(TIMING,BASE,read(BASE/"collection/protocol.json")["lanes"])
        if not checked["terminal"] or len(source_plan["candidates"])!=4:
            raise ValueError("Expected the sealed original baseline and four timing-only source lanes")
        _,records,validation=split(RUN,BASE)
        records,opening_sha=read_aligned(BASE,records,OPENING)
        with ExitStack() as stack:
            for path in LOCKS:
                fcntl.flock(stack.enter_context(path.open("rb")),fcntl.LOCK_EX|fcntl.LOCK_NB)
            if stopped():
                return
            cap=OUT/"capture"
            status("capturing_and_replaying_timing_variants",planned_columns=4,planned_replacements=8)
            run("align_depth_grasp_opening.py","--output",str(cap),"--timing-view-source",str(TIMING))
            seal=read(cap/"finished.json")
            if not seal["complete"]:
                status("not_started",reason="Some timing recollections failed verification; no training started",capture=seal)
                return
            new,timing_sha=read_view(BASE,records,validation,cap)
            replaced=[(a,b) for a,b in zip(records,new,strict=True) if a["file"]!=b["file"]]
            if (len(new)!=39 or len(replaced)!=8 or opening_sha!=read(OLD/"fit/protocol.json")["aligned_training_view_sha256"]
                    or any(a["job"]!=b["job"] or a["frames"]!=b["frames"] for a,b in replaced)):
                raise ValueError("Timing capture changed the baseline training roster or sequence lengths")
            if stopped():
                return
            fit=OUT/"fit"
            options=["--aligned",str(OPENING),"--timing-view",str(cap)]
            status("training_verified_replacement_timing",train_episodes=39,replaced=8,view=timing_sha)
            run("train_depth_grasp_rebuilt_dit.py","--residual-arm","--output",str(fit),*options)
            b,n=(read(x/"protocol.json") for x in (OLD/"fit",fit))
            f,g=(read(x/"finished.json") for x in (OLD/"fit",fit))
            keys=("training_episode_ids","validation_episode_ids","rebuilt_manifest_sha256","aligned_training_view_sha256",
                  "executed_supervision_steps","action_encoding","normalization_train_only")
            if (any(b[k]!=n[k] for k in keys) or n["timing_replacement_view_sha256"]!=timing_sha
                    or not f["epochs"]==g["epochs"]==16 or f["optimizer_updates"]!=g["optimizer_updates"] or g["promoted"]
                    or g["candidate_sha256"]!=digest(fit/"latest.pt")):
                raise ValueError("Timing fit is not the approved isolated data replacement")
            if stopped():
                return
            comp=OUT/"comparison"
            status("validating_unchanged_36_column_benchmark",weight=g["candidate_sha256"])
            run("evaluate_depth_grasp_rebuilt_scene.py","--output",str(comp),"--prefix-dit",str(fit),*options)
            result=audit(comp,fit=fit)
            if not result["terminal"] or result["checked_weight_sha256"]!=g["candidate_sha256"]:
                raise ValueError("Incomplete fixed-scene timing comparison")
            write(OUT/"same_start_comparison.json",version_pairs(ref,comp))
            status("finished",comparison=read(comp/"finished.json"))
    except Exception as exc:
        status("failed",reason=str(exc))
        raise


def stage(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline

    stage_pipeline(encoded,OUT,QUEUE,TRANSITION,SCRIPT,HELPERS,OVERLAY,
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
