"""Collect collision-free late corrections, add them to the early cohort, and re-evaluate."""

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
from queue_depth_grasp_joint_velocity import HELPERS as PREVIOUS_HELPERS, OUT as VELOCITY, QUEUE as EARLIER
from queue_depth_grasp_target_observation import OUT as TARGET


OUT = ROOT/"depth_grasp_pilot50_late_corrective_dit_v01"
QUEUE = (*EARLIER, VELOCITY)
SCRIPT = "queue_depth_grasp_late_recovery.py"
HELPERS = (*PREVIOUS_HELPERS, "queue_depth_grasp_joint_velocity.py")
OVERLAY = ("audit_depth_grasp_late_recovery.py", "depth_grasp_recovery_prefix.py",
           "align_depth_grasp_opening.py", "capture_depth_grasp_recovery.py",
           "depth_grasp_corrective_view.py", "train_depth_grasp_rebuilt_dit.py",
           "evaluate_depth_grasp_rebuilt_scene.py")


def worker(out=OUT, predecessors=QUEUE, *, record_handoff=False):
    import fcntl
    from audit_depth_grasp_late_recovery import review
    from audit_depth_grasp_rollout_comparison import audit
    from audit_depth_grasp_version_pairs import version_pairs

    def status(phase, **fields):
        write(out/"status.json", dict(pid=os.getpid(), phase=phase, **fields))

    def stopped():
        if not (out/"STOP").exists():
            return False
        status("not_started", reason="STOP requested before the next stage")
        return True

    def run(script, *args, timeout):
        check_volume(out)
        check_frozen(out/"code", read(out/"code_hashes.json"))
        if (os.environ.get("CUDA_VISIBLE_DEVICES")!="0"
                or command("nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader")!=GPU_UUID
                or command("nvidia-smi","-i","0","--query-compute-apps=pid","--format=csv,noheader")):
            raise RuntimeError("GPU0 is occupied or changed; no process interrupted")
        subprocess.run([sys.executable,"-B","-u",str(out/"code"/script),"--run",str(RUN),
                        "--rebuilt",str(BASE),*args],cwd=out,check=True,timeout=timeout)

    try:
        until=time.monotonic()+30
        while not (out/"launch.json").exists():
            if time.monotonic()>until:
                raise TimeoutError("Launch identity not available")
            time.sleep(.1)
        r=read(out/"launch.json")
        if (r["pid"]!=os.getpid() or r["start_ticks"]!=identity(Path("/proc/self"))[1] or r["gpu"]!=0
                or r["owner_token_sha256"]!=sha(os.environ["FORCE_OWNER_TOKEN"].encode())
                or r["code_manifest_sha256"]!=sha((out/"code_hashes.json").read_bytes())):
            raise RuntimeError("Late recovery queue identity changed")
        until=time.monotonic()+48*3600
        while True:
            if stopped():
                return
            pending=[p.name for p in predecessors if not quiescent(p)]
            if not pending:
                break
            status("waiting_for_existing_gpu0_pipeline",pending=pending)
            if time.monotonic()>until:
                raise TimeoutError("Existing GPU0 queue exceeded the wait budget")
            time.sleep(10)
        base=EARLY/"comparison"
        if not (base/"finished.json").is_file():
            status("not_started",reason="No sealed early-corrective physical evaluation")
            return
        for old in (EARLY,TARGET,VELOCITY):
            folder=old/"comparison"
            if (folder/"finished.json").is_file() and read(folder/"finished.json")["learned_passes"]==36:
                proved=audit(folder)
                if proved["terminal"] and proved["counts"].get("learned_full_pass",0)==36:
                    status("not_started",reason=f"{old.name} already passed all 36 columns")
                    return
        if record_handoff:
            recover=ROOT/"depth_grasp_pilot50_eval_import_recovery_v01"
            for source in (OUT,VELOCITY,TARGET):
                comp=recover/source.name.removeprefix("depth_grasp_pilot50_")/"comparison"
                if (comp/"finished.json").is_file() and read(comp/"finished.json")["learned_passes"]==36:
                    if audit(comp,fit=source/"fit")["counts"].get("learned_full_pass",0)==36:
                        status("not_started",reason=f"{source.name} already passed all 36 columns")
                        return
        with ExitStack() as stack:
            for lock in LOCKS:
                fcntl.flock(stack.enter_context(lock.open("rb")),fcntl.LOCK_EX|fcntl.LOCK_NB)
            if stopped():
                return
            variant=RUN.parent/"beverage_shelf_lift800_v2_8fz9ope8/variant.json"
            late_plan=review(base,BASE,Path(read(variant)["extended_robot_urdf"]))
            eligible=[r for r in late_plan["results"] if r["status"]=="requires_physical_recheck"]
            write(out/"eligibility.json",{**late_plan,"results":[
                {k:v for k,v in r.items() if k not in ("expected_frames","initial_fingerprint")} for r in late_plan["results"]]})
            if not eligible:
                status("not_started",reason="No eligible late recovery prefix")
                return
            capture=out/"capture"
            status("capturing_late_guarded_expert_suffixes",planned=len(eligible))
            run("align_depth_grasp_opening.py","--output",str(capture),"--recovery-baseline",str(EARLY),
                "--late-recovery","--bounded-handoff",*(["--record-handoff"] if record_handoff else []),
                timeout=14400)
            c=read(capture/"finished.json")
            m=capture/"verified_corrective_examples.json"
            if c["attempted"]!=len(eligible) or c["promoted"] or c["training_view_sha256"]!=sha(m.read_bytes()):
                raise ValueError("Late capture did not complete the approved roster")
            if c["verified"]==0:
                status("not_started",reason="No late column passed independent three-row replay",capture=c)
                return
            if record_handoff:
                verify_handoff_cohort(OUT/"capture",capture)
            if stopped():
                return
            options=["--aligned",str(OPENING),"--corrective",str(EARLY/"capture"),"--late-corrective",str(capture)]
            fit=out/"fit"
            status("refitting_after_verified_late_capture",verified=c["verified"])
            run("train_depth_grasp_rebuilt_dit.py","--output",str(fit),"--residual-arm",*options,timeout=21600)
            f=read(fit/"finished.json")
            p=read(fit/"protocol.json")
            prior=read(EARLY/"fit/protocol.json")
            original_ids=prior["training_episode_ids"]
            new_ids=[a["job"]["id"] for a in read(m)["examples"]]
            if (f["epochs"]!=16 or f["optimizer_updates"]<=0 or f["promoted"]
                    or f["candidate_sha256"]!=sha((fit/"latest.pt").read_bytes())
                    or p["training_episode_ids"]!=original_ids+new_ids
                    or p["validation_episode_ids"]!=prior["validation_episode_ids"]
                    or p["corrective_training_view_sha256"]!=prior["corrective_training_view_sha256"]
                    or p["late_corrective_training_view_sha256"]!=c["training_view_sha256"]):
                raise ValueError("Refit did not preserve the entire early cohort and new verified suffixes")
            if stopped():
                return
            comp=out/"comparison"
            status("validating_late_corrective_policy_all_36",candidate=f["candidate_sha256"])
            run("evaluate_depth_grasp_rebuilt_scene.py","--output",str(comp),"--prefix-dit",str(fit),*options,timeout=21600)
            verified=audit(comp)
            if not verified["terminal"] or verified["checked_weight_sha256"]!=f["candidate_sha256"]:
                raise ValueError("Late-corrective physical comparison is incomplete")
            write(out/"same_start_comparison.json",version_pairs(base,comp))
            status("finished",capture=c,result=read(comp/"finished.json"))
    except Exception as exc:
        status("failed",reason=str(exc))
        raise


def verify_handoff_cohort(old, new):
    from depth_grasp_recovery_prefix import LATE_COLLECTION, LATE_HANDOFF_COLLECTION
    summaries=[]
    for root,expected in ((old,LATE_COLLECTION),(new,LATE_HANDOFF_COLLECTION)):
        protocol=read(root/"protocol.json")
        summary=root/"summary.json"
        manifest=root/"verified_corrective_examples.json"
        receipt=read(root/"finished.json")
        view=read(manifest)
        rows=read(summary)
        if (protocol.pop("protocol")!=expected
                or receipt["training_view_sha256"]!=sha(manifest.read_bytes())
                or view["summary_sha256"]!=sha(summary.read_bytes())
                or view["source_protocol_sha256"]!=sha((root/"protocol.json").read_bytes())
                or len(rows)!=receipt["attempted"]):
            raise ValueError("Late recording protocol or seal changed")
        summaries.append((protocol,rows))
    (p,a),(q,b)=summaries
    if p!=q or [(x["actor"],x["accepted"]) for x in a]!=[(x["actor"],x["accepted"]) for x in b]:
        raise ValueError("Brake-view replay did not preserve the fixed late corrective column cohort")
    for x,y in zip(a,b,strict=True):
        if x["accepted"]:
            if ([r["sha256"] for r in x["replayed_rows"]]!=[r["sha256"] for r in y["replayed_rows"]]
                    or x["recordings"][2]["sha256"]!=y["recordings"][2]["sha256"]
                    or y["replayed_first_handoff"]["base_sha256"]!=x["recordings"][0]["sha256"]):
                raise ValueError("Expert tails changed in the brake-view replay")


def stage(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline

    stage_pipeline(encoded,OUT,QUEUE,VELOCITY,SCRIPT,HELPERS,OVERLAY,
                   ("depth_grasp_recovery_handoff.py","audit_depth_grasp_rollout_comparison.py",
                    "audit_depth_grasp_version_pairs.py","collect_depth_grasp_uninterrupted.py"))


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
