"""Capture true later-pick states and retrain only after the verified dataset seal."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import time

from queue_depth_grasp_corrective import OPENING, OUT as EARLY
from queue_depth_grasp_endpoint_probe import (BASE, GPU_UUID, PY, ROOT, RUN, check_frozen,
    check_volume, command, identity, quiescent, read, sha, write)
from queue_depth_grasp_late_recovery import HELPERS as EARLIER_HELPERS, OUT as LATE


RECOVERY = ROOT/"depth_grasp_pilot50_eval_import_recovery_v01"
HANDOFF = ROOT/"depth_grasp_pilot50_handoff_corrective_dit_v02"
OUT = ROOT/"depth_grasp_pilot50_next_rows_dit_v02"
QUEUE = (RECOVERY,HANDOFF)
SCRIPT = "queue_depth_grasp_next_rows.py"
HELPERS = (*EARLIER_HELPERS,"queue_depth_grasp_late_recovery.py")
OVERLAY = ("align_depth_grasp_opening.py","depth_grasp_next_row_context.py","capture_depth_grasp_next_rows.py",
           "evaluate_depth_grasp_sequence.py","collect_depth_grasp_uninterrupted.py",
           "train_depth_grasp_rebuilt_dit.py","evaluate_depth_grasp_rebuilt_scene.py","audit_depth_grasp_version_pairs.py",
           "verify_depth_grasp_lane_evidence.py")


def worker():
    import fcntl
    from queue_depth_grasp_arm_dynamics import LOCKS
    from audit_depth_grasp_rollout_comparison import audit
    from audit_depth_grasp_version_pairs import version_pairs
    from depth_grasp_next_row_context import review
    from depth_grasp_target_anchor import digest

    def status(phase,**details):
        write(OUT/"status.json",dict(pid=os.getpid(),phase=phase,**details))

    def stopped():
        if (OUT/"STOP").exists():
            status("not_started",reason="STOP requested before the next independent stage")
            return True
        return False

    def run(script,*args,timeout=21600):
        check_volume(OUT)
        check_frozen(OUT/"code",read(OUT/"code_hashes.json"))
        if (os.environ.get("CUDA_VISIBLE_DEVICES")!="0"
                or command("nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader")!=GPU_UUID
                or command("nvidia-smi","-i","0","--query-compute-apps=pid","--format=csv,noheader")):
            raise RuntimeError("GPU0 not exclusively available; no process interrupted")
        subprocess.run([str(PY),"-B","-u",str(OUT/"code"/script),"--run",str(RUN),"--rebuilt",str(BASE),*args],
                       cwd=OUT,check=True,timeout=timeout)

    try:
        deadline=time.monotonic()+30
        while not (OUT/"launch.json").exists():
            if time.monotonic()>deadline:
                raise TimeoutError("Missing launch identity")
            time.sleep(.1)
        launch=read(OUT/"launch.json")
        if (launch["pid"]!=os.getpid() or launch["start_ticks"]!=identity(Path("/proc/self"))[1]
                or launch["gpu"]!=0 or launch["owner_token_sha256"]!=sha(os.environ["FORCE_OWNER_TOKEN"].encode())
                or launch["code_manifest_sha256"]!=digest(OUT/"code_hashes.json")):
            raise ValueError("Post-retirement launch identity changed")
        deadline=time.monotonic()+48*3600
        while True:
            if stopped():
                return
            pending=[p.name for p in QUEUE if not quiescent(p)]
            if not pending:
                break
            status("waiting_for_existing_gpu0_pipeline",pending=pending)
            if time.monotonic()>deadline:
                raise TimeoutError("Waited 48 hours for the existing GPU0 jobs")
            time.sleep(10)
        source=RECOVERY/"late_corrective_dit_v01/comparison"
        original_fit=LATE/"fit"
        if not (source/"finished.json").is_file():
            status("not_started",reason="No sealed late-corrective comparison")
            return
        for root,fit in ((source,original_fit),(HANDOFF/"comparison",HANDOFF/"fit")):
            if (root/"finished.json").is_file() and read(root/"finished.json")["learned_passes"]==36:
                if audit(root,fit=fit)["counts"].get("learned_full_pass",0)==36:
                    status("not_started",reason=f"{root} already passed all 36 columns")
                    return
        proof=review(source,BASE,fit=original_fit)
        candidates=[r for r in proof["results"] if r["status"]=="requires_physical_recheck"]
        if not proof["terminal_source"] or not candidates:
            status("not_started",reason="No original fit column with verified first exit and failed second entry")
            return
        with ExitStack() as stack:
            for lock in LOCKS:
                fcntl.flock(stack.enter_context(lock.open("rb")),fcntl.LOCK_EX|fcntl.LOCK_NB)
            if stopped():
                return
            cap=OUT/"capture"
            status("capturing_post_retirement_expert_rollouts",planned=len(candidates))
            run("align_depth_grasp_opening.py","--output",str(cap),"--post-retirement-comparison",str(source),
                "--post-retirement-fit",str(original_fit),timeout=14400)
            end=read(cap/"finished.json")
            if end["attempted"]!=len(candidates) or end["promoted"]:
                raise ValueError("Post-retirement capture did not process all fixed candidates")
            if not end["verified"]:
                status("not_started",reason="No independently verified two-row expert suffix",capture=end)
                return
            from capture_depth_grasp_next_rows import read_view
            rows,view_hash=read_view(BASE,cap)
            if stopped():
                return
            opts=["--aligned",str(OPENING),"--corrective",str(EARLY/"capture"),
                  "--late-corrective",str(LATE/"capture"),"--next-row-corrective",str(cap)]
            fit=OUT/"fit"
            status("refitting_post_retirement_policy",verified=len(rows))
            run("train_depth_grasp_rebuilt_dit.py","--residual-arm","--output",str(fit),*opts)
            old,new=(read(d/"protocol.json") for d in (original_fit,fit))
            receipt=read(fit/"finished.json")
            lineage=("validation_episode_ids","action_encoding","rebuilt_manifest_sha256","aligned_training_view_sha256",
                     "corrective_training_view_sha256","late_corrective_training_view_sha256")
            if (any(old[k]!=new[k] for k in lineage) or new["next_row_training_view_sha256"]!=view_hash
                    or new["training_episode_ids"]!=old["training_episode_ids"]+[r["job"]["id"] for r in rows]
                    or receipt["epochs"]!=16 or receipt["optimizer_updates"]<=0 or receipt["promoted"]
                    or receipt["candidate_sha256"]!=digest(fit/"latest.pt")):
                raise ValueError("Refit changed the original cohort or lacks a valid checkpoint")
            if stopped():
                return
            dest=OUT/"comparison"
            status("validating_post_retirement_policy_all_36",candidate=receipt["candidate_sha256"])
            run("evaluate_depth_grasp_rebuilt_scene.py","--output",str(dest),"--prefix-dit",str(fit),*opts)
            checked=audit(dest,fit=fit)
            if not checked["terminal"] or checked["checked_weight_sha256"]!=receipt["candidate_sha256"]:
                raise ValueError("Full fixed-scene pre/post-retirement comparison is incomplete")
            write(OUT/"same_start_comparison.json",version_pairs(source,dest,old_fit=original_fit))
            status("finished",capture=end,comparison=read(dest/"finished.json"))
    except Exception as exc:
        status("failed",reason=str(exc))
        raise


def stage(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline
    stage_pipeline(encoded,OUT,QUEUE,HANDOFF,SCRIPT,HELPERS,OVERLAY,
                   ("audit_depth_grasp_rollout_comparison.py",))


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
