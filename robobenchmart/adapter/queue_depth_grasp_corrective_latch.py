"""Run simulator-only gripper counterfactuals on actual lost-hold cases."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
import time

from queue_depth_grasp_arm_dynamics import LOCKS
from queue_depth_grasp_corrective import OPENING, OUT as EARLY
from queue_depth_grasp_corrective_dynamics import HELPERS as PREVIOUS_HELPERS, OUT as DYNAMICS, QUEUE as EARLIER
from queue_depth_grasp_endpoint_probe import (BASE, GPU_UUID, ROOT, RUN, check_frozen,
    check_volume, command, identity, quiescent, read, sha, write)


OUT = ROOT/"depth_grasp_pilot50_corrective_grip_latch_v01"
QUEUE = (*EARLIER,DYNAMICS)
SCRIPT = "queue_depth_grasp_corrective_latch.py"
HELPERS = (*PREVIOUS_HELPERS,"queue_depth_grasp_corrective_dynamics.py")
OVERLAY = ("depth_grasp_latch_pairing.py","evaluate_depth_grasp_rebuilt_scene.py")


def worker():
    import fcntl
    from audit_depth_grasp_rollout_comparison import audit
    from depth_grasp_latch_pairing import loss_candidate
    from depth_grasp_target_anchor import digest
    from verify_depth_grasp_lane_evidence import inspect_held_prefix

    def status(phase, **fields):
        write(OUT/"status.json",dict(pid=os.getpid(),phase=phase,**fields))

    try:
        start=time.monotonic()
        while not (OUT/"launch.json").is_file():
            if time.monotonic()-start>30:
                raise TimeoutError("Launch identity unavailable")
            time.sleep(.1)
        r=read(OUT/"launch.json")
        if (r["pid"]!=os.getpid() or r["start_ticks"]!=identity(Path("/proc/self"))[1] or r["gpu"]!=0
                or r["owner_token_sha256"]!=sha(os.environ["FORCE_OWNER_TOKEN"].encode())
                or r["code_manifest_sha256"]!=sha((OUT/"code_hashes.json").read_bytes())):
            raise RuntimeError("Corrective grip diagnostic identity changed")
        while True:
            if (OUT/"STOP").exists():
                status("not_started",reason="STOP requested")
                return
            pending=[p.name for p in QUEUE if not quiescent(p)]
            if not pending:
                break
            status("waiting_for_existing_gpu0_pipeline",pending=pending)
            if time.monotonic()-start>48*3600:
                raise TimeoutError("Existing GPU0 queue exceeded the wait budget")
            time.sleep(10)
        original=EARLY/"comparison"
        if not (original/"finished.json").is_file():
            status("not_started",reason="No sealed same-checkpoint corrective evaluation")
            return
        proved=audit(original)
        if not proved["terminal"]:
            raise ValueError("Incomplete original result")
        if proved["counts"].get("learned_full_pass",0)==36:
            status("not_started",reason="Baseline already completed all 36 columns")
            return
        p=read(original/"protocol.json")
        if p["protocol"]!="full_combined_scene_corrective_relative_dit_v1":
            raise ValueError("Wrong corrective baseline protocol")
        plans={}
        ref=original/"learned"
        for lane in p["lanes"]:
            k=lane[0]
            name=f"level_{k['level']}_column_{k['column']:02d}.json"
            if candidate:=loss_candidate(ref,read(ref/name)):
                plans[k["level"],k["column"]]=candidate
        if not plans:
            status("not_started",reason="No physically confirmed grasp-loss cases")
            return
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
                raise RuntimeError("GPU0 unavailable; no existing process modified")
            dest=OUT/"comparison"
            status("paired_corrective_grip_latch",physical_interventions=len(plans))
            subprocess.run([sys.executable,"-B","-u",str(OUT/"code/evaluate_depth_grasp_rebuilt_scene.py"),
                "--run",str(RUN),"--rebuilt",str(BASE),"--output",str(dest),"--prefix-dit",str(EARLY/"fit"),
                "--aligned",str(OPENING),"--corrective",str(EARLY/"capture"),
                "--paired-grip-latch-baseline",str(original)],cwd=OUT,check=True,timeout=7200)
            final=read(dest/"finished.json")
            protocol=read(dest/"protocol.json")
            all_rows=read(dest/"summary.json")
            paired=[q for q in all_rows if q["valid_pair"]]
            logged={(q["level"],q["column"]):q["candidate"] for q in all_rows if q["candidate"] is not None}
            key=lambda q: (q["level"],q["column"],q["sku"])
            source_hashes={f:digest(original/f) for f in ("protocol.json","summary.json","finished.json")}
            if (final["columns"]!=len(all_rows) or len(all_rows)!=36 or logged!=plans
                    or [key(q) for q in all_rows]!=[key(lane[0]) for lane in p["lanes"]]
                    or final["isolated_grip_loss_cases"]!=len(plans) or final["exact_paired_columns"]!=len(paired)
                    or final["recorded_losses_avoided"]!=sum(q["avoided_recorded_loss"] for q in paired)
                    or final["latched_paired_full_passes"]!=sum(q["latched_full_pass"] for q in paired)
                    or not final["uses_simulator_grasp_flag"] or final["promoted"]
                    or protocol["protocol"]!="paired_corrective_simulator_grip_latch_v1"
                    or protocol["checkpoint_sha256"]!=proved["checked_weight_sha256"]
                    or protocol["no_return_reference_sha256"]!=source_hashes):
                raise ValueError("Corrective latch receipt did not match the same-policy physical pairs")
            evidence=[]
            for q in paired:
                lane=next(col for col in p["lanes"] if (col[0]["level"],col[0]["column"])==(q["level"],q["column"]))
                name=f"level_{q['level']}_column_{q['column']:02d}.json"
                r=read(dest/"latched"/name)
                exits=inspect_held_prefix(dest/"latched",lane,r,protocol)
                if (exits["strict_held_exits"]==3 and r["completed_without_prior_row_disturbance"])!=q["latched_full_pass"]:
                    raise ValueError("Strict held exits disagree with the scored latch pair")
                evidence.append(dict(sku=q["sku"],**exits))
            write(OUT/"paired_physical_exits.json",evidence)
            status("finished",comparison=final)
    except Exception as exc:
        status("failed",reason=str(exc))
        raise


def stage(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline

    stage_pipeline(encoded,OUT,QUEUE,DYNAMICS,SCRIPT,HELPERS,OVERLAY,
                   ("audit_depth_grasp_hold_stability.py","depth_grasp_return_pairing.py",
                    "verify_depth_grasp_lane_evidence.py","audit_depth_grasp_rollout_comparison.py"))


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
