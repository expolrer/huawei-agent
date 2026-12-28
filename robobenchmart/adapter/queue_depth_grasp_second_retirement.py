"""Capture a second live successor, then refit the original cohort plus verified expert suffixes."""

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
    "opening_arm_supervision_dit_v02", "retirement_timing_probe_v01"))
PARENT = QUEUE[-1]
PREVIOUS = QUEUE[2]
OUT = ROOT/"depth_grasp_pilot50_second_retirement_dit_v01"
EXPANDED = ROOT/"depth_grasp_pilot50_third_retirement_dit_v01"
EXPANDED_QUEUE = (*QUEUE,OUT,*(ROOT/f"depth_grasp_pilot50_{name}" for name in (
    "confirmed_hold_dit_v01","live_successor_probe_v01","approach_launch_dit_v01")))
NEW_CONTEXTS = (("PearCiderBottle",4,6),("PlumWineBottle",4,8),("KombuchaBottle",4,10))
SCRIPT = "queue_depth_grasp_second_retirement.py"
HELPERS = (*COMMON,"queue_depth_grasp_joint_velocity.py")
OVERLAY = ("capture_depth_grasp_next_rows.py","depth_grasp_next_row_context.py")


def verify_new_suffixes(receipt, rows, expected):
    if (receipt["attempted"]!=len(expected) or receipt["promoted"] or type(receipt["verified"]) is not int
            or not 1<=receipt["verified"]<=len(expected) or len(rows)!=2*receipt["verified"]):
        raise ValueError("Capture receipt does not match its planned successor coverage")
    found=[]
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        a,b=a["job"],b["job"]
        key=tuple(a[k] for k in ("sku","level","column"))
        if (key!=tuple(b[k] for k in ("sku","level","column")) or (a["row"],b["row"])!=(2,3)
                or a["split"]!="train" or b["split"]!="train" or key not in expected or key in found):
            raise ValueError("Only complete verified suffixes of the planned training columns may be appended")
        found.append(key)
    if found!=[key for key in expected if key in found]:
        raise ValueError("Capture changed the original roster order")


def worker(out=OUT):
    import fcntl
    from audit_depth_grasp_rollout_comparison import audit
    from audit_depth_grasp_version_pairs import version_pairs
    from capture_depth_grasp_next_rows import extend_bundle, read_view, seal_bundle
    from depth_grasp_next_row_context import review
    from depth_grasp_target_anchor import digest

    if out not in (OUT,EXPANDED):
        raise ValueError("Unexpected frozen successor output")
    expanded=out==EXPANDED
    queue=EXPANDED_QUEUE if expanded else QUEUE
    parent=OUT if expanded else PREVIOUS
    expected=NEW_CONTEXTS if expanded else (("SportsDrinkPET",4,11),)

    def status(phase,**details):
        write(out/"status.json",dict(pid=os.getpid(),phase=phase,**details))

    def stopped():
        if (out/"STOP").exists():
            status("not_started",reason="STOP requested before an independent stage")
            return True
        return False

    def run(script,*args,timeout):
        check_volume(out)
        check_frozen(out/"code",read(out/"code_hashes.json"))
        if (os.environ.get("CUDA_VISIBLE_DEVICES")!="0"
                or command("nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader")!=GPU_UUID
                or command("nvidia-smi","-i","0","--query-compute-apps=pid","--format=csv,noheader")):
            raise RuntimeError("GPU0 is not exclusively available; no process interrupted")
        env=dict(os.environ,XDG_CACHE_HOME=str(out/"tmp"),CUDA_CACHE_PATH=str(out/"tmp"))
        subprocess.run([str(PY),"-B","-u",str(out/"code"/script),"--run",str(RUN),"--rebuilt",str(BASE),*args],
                       cwd=out,env=env,check=True,timeout=timeout)

    try:
        deadline=time.monotonic()+30
        while not (out/"launch.json").is_file():
            if time.monotonic()>deadline:
                raise TimeoutError("Missing launch identity")
            time.sleep(.1)
        launch=read(out/"launch.json")
        if (launch["pid"]!=os.getpid() or launch["start_ticks"]!=identity(Path("/proc/self"))[1]
                or launch["gpu"]!=0 or launch["owner_token_sha256"]!=sha(os.environ["FORCE_OWNER_TOKEN"].encode())
                or launch["code_manifest_sha256"]!=digest(out/"code_hashes.json")):
            raise ValueError("Second retirement launch identity changed")

        deadline=time.monotonic()+48*3600
        while not stopped():
            pending=[p.name for p in queue if not quiescent(p)]
            if not pending:
                break
            status("waiting_for_existing_gpu0_pipeline",pending=pending)
            if time.monotonic()>deadline:
                raise TimeoutError("Waited 48 hours for the existing GPU0 jobs")
            time.sleep(10)
        else:
            return
        for root in queue:
            comp=root/"comparison"
            end=comp/"finished.json"
            if end.is_file() and read(end).get("learned_passes")==36:
                result=audit(comp,fit=root/"fit")
                if result["terminal"] and result["counts"].get("learned_full_pass",0)==36:
                    status("not_started",reason="A prior pure candidate passed all 36 columns")
                    return

        source=parent/"comparison"
        old_fit=parent/"fit"
        previous=parent/("training_view" if expanded else "capture")
        proof=review(source,BASE,fit=old_fit)
        candidates=[x for x in proof["results"] if x["status"]=="requires_physical_recheck"]
        old=read(old_fit/"protocol.json")
        old_rows,old_view=read_view(BASE,previous)
        earlier=[("TonicWaterCan",2),("TonicWaterCan",3)]
        if expanded:
            earlier.extend([("SportsDrinkPET",2),("SportsDrinkPET",3)])
        if (not proof["terminal_source"] or tuple((x["sku"],x["level"],x["column"]) for x in candidates)!=expected
                or proof["checkpoint_sha256"]!=read(old_fit/"finished.json")["candidate_sha256"]
                or old["next_row_training_view_sha256"]!=old_view
                or [(x["job"]["sku"],x["job"]["row"]) for x in old_rows]!=earlier):
            raise ValueError("Expected the exact sealed successors and the unchanged earlier expert rows")

        with ExitStack() as stack:
            for lock in LOCKS:
                fcntl.flock(stack.enter_context(lock.open("rb")),fcntl.LOCK_EX|fcntl.LOCK_NB)
            if stopped():
                return
            capture=out/"capture"
            status("capturing_verified_live_successor_suffixes",checkpoint=proof["checkpoint_sha256"],planned=len(expected))
            run("align_depth_grasp_opening.py","--output",str(capture),"--post-retirement-comparison",str(source),
                "--post-retirement-fit",str(old_fit),timeout=1800)
            end=read(capture/"finished.json")
            if (end["attempted"]!=len(expected) or end["promoted"] or type(end["verified"]) is not int
                    or end["verified"] not in range(len(expected)+1)):
                raise ValueError("Capture receipt does not match the locked successor")
            if not end["verified"]:
                status("not_started",reason="No independently replayed live successor suffix",capture=end)
                return
            newer,_=read_view(BASE,capture)
            verify_new_suffixes(end,newer,expected)
            bundle=out/"training_view"
            combined,seal=(extend_bundle(BASE,bundle,previous,capture,old_view) if expanded else
                           seal_bundle(BASE,bundle,[previous,capture]))
            if combined!=old_rows+newer or stopped():
                if combined!=old_rows+newer:
                    raise ValueError("Training bundle reordered or lost an existing example")
                return
            opts=["--aligned",str(ROOT/"depth_grasp_pilot50_opening_aligned_dit_v01/aligned"),
                  "--corrective",str(ROOT/"depth_grasp_pilot50_corrective_relative_dit_v03/capture"),
                  "--late-corrective",str(ROOT/"depth_grasp_pilot50_late_corrective_dit_v01/capture"),
                  "--next-row-corrective",str(bundle)]
            fit=out/"fit"
            status("refitting_verified_successor_suffixes",new_episodes=len(newer),view_sha256=seal)
            run("train_depth_grasp_rebuilt_dit.py","--residual-arm","--output",str(fit),*opts,timeout=21600)
            fresh=read(fit/"protocol.json")
            receipt=read(fit/"finished.json")
            keys=("validation_episode_ids","action_encoding","rebuilt_manifest_sha256","aligned_training_view_sha256",
                  "corrective_training_view_sha256","late_corrective_training_view_sha256")
            if (any(old[k]!=fresh[k] for k in keys) or fresh["next_row_training_view_sha256"]!=seal
                    or fresh["training_episode_ids"]!=old["training_episode_ids"]+[x["job"]["id"] for x in newer]
                    or receipt["epochs"]!=16 or receipt["optimizer_updates"]<=0 or receipt["promoted"]
                    or receipt["candidate_sha256"]!=digest(fit/"latest.pt")):
                raise ValueError("Refit did not preserve the prior cohort and exact verified additions")
            if stopped():
                return
            output=out/"comparison"
            status("validating_pure_policy_all_36",candidate=receipt["candidate_sha256"])
            run("evaluate_depth_grasp_rebuilt_scene.py","--output",str(output),"--prefix-dit",str(fit),*opts,timeout=21600)
            result=audit(output,fit=fit)
            if not result["terminal"] or result["checked_weight_sha256"]!=receipt["candidate_sha256"]:
                raise ValueError("The exact candidate did not finish the original 36-column benchmark")
            write(out/"same_start_comparison.json",version_pairs(source,output,old_fit=old_fit))
            status("finished",capture=end,comparison=read(output/"finished.json"))
    except Exception as exc:
        status("failed",reason=str(exc))
        raise


def stage(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline
    stage_pipeline(encoded,OUT,QUEUE,PARENT,SCRIPT,HELPERS,OVERLAY,(
        "align_depth_grasp_opening.py","collect_depth_grasp_uninterrupted.py","verify_depth_grasp_lane_evidence.py",
        "train_depth_grasp_rebuilt_dit.py","evaluate_depth_grasp_rebuilt_scene.py","audit_depth_grasp_version_pairs.py"))


def stage_expanded(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline
    stage_pipeline(encoded,EXPANDED,EXPANDED_QUEUE,OUT,SCRIPT,(),("capture_depth_grasp_next_rows.py",),(
        "depth_grasp_next_row_context.py","align_depth_grasp_opening.py","collect_depth_grasp_uninterrupted.py",
        "train_depth_grasp_rebuilt_dit.py","evaluate_depth_grasp_rebuilt_scene.py","audit_depth_grasp_version_pairs.py"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--deploy",action="store_true")
    mode.add_argument("--worker",action="store_true")
    if parser.parse_args().worker:
        worker(Path.cwd())
    else:
        from queue_depth_grasp_joint_velocity import deploy_pipeline
        deploy_pipeline(SCRIPT,HELPERS,OVERLAY)
