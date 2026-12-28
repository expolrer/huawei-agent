"""Isolate arm command dynamics without changing the corrective checkpoint or roster."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
import time

from queue_depth_grasp_arm_dynamics import LOCKS
from queue_depth_grasp_corrective import OPENING, OUT as EARLY
from queue_depth_grasp_endpoint_probe import (BASE, GPU_UUID, ROOT, RUN, check_frozen,
    check_volume, command, identity, quiescent, read, sha, write)
from queue_depth_grasp_joint_velocity import OUT as VELOCITY
from queue_depth_grasp_late_recovery import HELPERS as PREVIOUS_HELPERS, OUT as LATE, QUEUE as EARLIER
from queue_depth_grasp_target_observation import OUT as TARGET


OUT = ROOT/"depth_grasp_pilot50_corrective_arm_dynamics_v01"
QUEUE = (*EARLIER, LATE)
SCRIPT = "queue_depth_grasp_corrective_dynamics.py"
HELPERS = (*PREVIOUS_HELPERS, "queue_depth_grasp_late_recovery.py")
OVERLAY = ("evaluate_depth_grasp_rebuilt_scene.py", "depth_grasp_return_pairing.py",
           "verify_depth_grasp_lane_evidence.py")


def verify_comparison(original, candidate):
    from depth_grasp_command_dynamics import ARM_DYNAMICS, paired_motion
    from depth_grasp_return_pairing import read_reference
    from verify_depth_grasp_lane_evidence import inspect_held_prefix, verify_pass

    p=read(candidate/"protocol.json")
    base=read(original/"protocol.json")
    if (p["protocol"]!="paired_corrective_arm_dynamics_only_v1"
            or p["arm_command_intervention"]!=ARM_DYNAMICS
            or not p["all_fixed_stock_columns"] or p["learned_policy_uses_simulator_planning_geometry"]
            or p["dit_action_encoding"]!=base["dit_action_encoding"]
            or p["held_out_columns"]!=base["held_out_columns"] or p["trained_columns"]!=base["trained_columns"]):
        raise ValueError("Unexpected corrected dynamics comparison contract")
    limits={key:p[key] for key in ("maximum_future_translation_m","maximum_future_rotation_deg","maximum_base_rotation_deg")}
    rows, proof=read_reference(original,p["lanes"],p["checkpoint_sha256"],
        p["rebuilt_provenance_sha256"],p["aligned_training_view_sha256"],limits,
        corrective_sha=p["corrective_training_view_sha256"])
    if proof != p["no_return_reference_sha256"]:
        raise ValueError("Original evaluation evidence changed")
    original_dir, bounded_dir=original/"learned", candidate/"bounded_arm"
    results=[]
    for lane, saved, prior in zip(p["lanes"],read(candidate/"summary.json"),rows,strict=True):
        key=lane[0]
        if any(saved[k]!=key[k] for k in ("level","column","sku")) or saved["original_full_pass"]!=prior["learned_full_pass"]:
            raise ValueError("Dynamics result no longer matches the original roster")
        n=f"level_{key['level']}_column_{key['column']:02d}.json"
        x,y=(read(d/n) for d in (original_dir,bounded_dir))
        motion=paired_motion(x,y,original_dir,bounded_dir,20)
        if any(saved[k]!=v for k,v in motion.items()):
            raise ValueError("Recorded limits or matched start disagree")
        progress=inspect_held_prefix(bounded_dir,lane,y,p)
        strict=progress["strict_held_exits"]==3 and y["completed_without_prior_row_disturbance"]
        if strict!=saved["bounded_full_pass"]:
            raise ValueError("Formal full pass disagrees with the independent evidence")
        if strict:
            verify_pass(bounded_dir,lane,y,p)
        results.append(dict(sku=key["sku"],same_start=motion["same_first_start"],passed=strict,
            original_pass=prior["learned_full_pass"],rows_attempted=len(y["rows"]),**progress))
    pairs=[r for r in results if r["same_start"]]
    got=dict(columns=len(results),same_first_starts=len(pairs),paired_original_passes=sum(r["original_pass"] for r in pairs),
             paired_bounded_passes=sum(r["passed"] for r in pairs),all_bounded_passes=sum(r["passed"] for r in results),
             promoted=False)
    if got!=read(candidate/"finished.json"):
        raise ValueError("Bounded-policy final receipt disagrees with saved traces")
    return dict(comparison=got,rows=results)


def worker():
    import fcntl
    from audit_depth_grasp_rollout_comparison import audit

    def status(phase, **fields):
        write(OUT/"status.json",dict(pid=os.getpid(),phase=phase,**fields))

    try:
        until=time.monotonic()+30
        while not (OUT/"launch.json").is_file():
            if time.monotonic()>until:
                raise TimeoutError("Launch identity unavailable")
            time.sleep(.1)
        launch=read(OUT/"launch.json")
        if (launch["pid"]!=os.getpid() or launch["start_ticks"]!=identity(Path("/proc/self"))[1]
                or launch["owner_token_sha256"]!=sha(os.environ["FORCE_OWNER_TOKEN"].encode())
                or launch["gpu"]!=0 or launch["code_manifest_sha256"]!=sha((OUT/"code_hashes.json").read_bytes())):
            raise RuntimeError("Corrective dynamics queue identity changed")
        until=time.monotonic()+48*3600
        while True:
            if (OUT/"STOP").exists():
                status("not_started",reason="STOP requested")
                return
            pending=[p.name for p in QUEUE if not quiescent(p)]
            if not pending:
                break
            status("waiting_for_existing_gpu0_pipeline",pending=pending)
            if time.monotonic()>until:
                raise TimeoutError("Existing GPU0 work exceeded the wait budget")
            time.sleep(10)
        original=EARLY/"comparison"
        if not (original/"finished.json").is_file():
            status("not_started",reason="No terminal same-weight corrective baseline")
            return
        for old in (EARLY,TARGET,VELOCITY,LATE):
            c=old/"comparison"
            if (c/"finished.json").exists() and read(c/"finished.json")["learned_passes"]==36:
                proof=audit(c)
                if proof["terminal"] and proof["counts"].get("learned_full_pass",0)==36:
                    status("not_started",reason=f"{old.name} already verified all 36 columns")
                    return
        verified=audit(original)
        if not verified["terminal"]:
            raise ValueError("Corrective baseline evidence is incomplete")
        with ExitStack() as stack:
            for lock in LOCKS:
                fcntl.flock(stack.enter_context(lock.open("rb")),fcntl.LOCK_EX|fcntl.LOCK_NB)
            if (OUT/"STOP").exists():
                status("not_started",reason="STOP requested")
                return
            check_volume(OUT)
            check_frozen(OUT/"code",read(OUT/"code_hashes.json"))
            if (os.environ.get("CUDA_VISIBLE_DEVICES")!="0"
                    or command("nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader")!=GPU_UUID
                    or command("nvidia-smi","-i","0","--query-compute-apps=pid","--format=csv,noheader")):
                raise RuntimeError("GPU0 is occupied or changed; no process interrupted")
            output=OUT/"comparison"
            argv=[sys.executable,"-B","-u",str(OUT/"code/evaluate_depth_grasp_rebuilt_scene.py"),
                  "--run",str(RUN),"--rebuilt",str(BASE),"--output",str(output),
                  "--prefix-dit",str(EARLY/"fit"),"--aligned",str(OPENING),"--corrective",str(EARLY/"capture"),
                  "--arm-dynamics-baseline",str(original)]
            status("paired_corrective_arm_dynamics_all_36",weight=verified["checked_weight_sha256"])
            subprocess.run(argv,cwd=OUT,check=True,timeout=21600)
            report=verify_comparison(original,output)
            write(OUT/"verification.json",report)
            status("finished",result=report["comparison"])
    except Exception as exc:
        status("failed",reason=str(exc))
        raise


def stage(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline

    stage_pipeline(encoded,OUT,QUEUE,LATE,SCRIPT,HELPERS,OVERLAY,
                   ("depth_grasp_command_dynamics.py","audit_depth_grasp_rollout_comparison.py",
                    "depth_grasp_corrective_view.py","train_depth_grasp_rebuilt_dit.py"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--deploy",action="store_true")
    mode.add_argument("--worker",action="store_true")
    if p.parse_args().worker:
        worker()
    else:
        from queue_depth_grasp_joint_velocity import deploy_pipeline
        deploy_pipeline(SCRIPT,HELPERS,OVERLAY)
