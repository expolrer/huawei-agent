"""Refit the sealed 103-example cohort with replay-certified pre-departure recovery."""

from contextlib import ExitStack
import os
from pathlib import Path
import subprocess

from queue_depth_grasp_arm_dynamics import LOCKS
from queue_depth_grasp_endpoint_probe import BASE, GPU_UUID, PY, ROOT, RUN, check_frozen, check_volume, command, identity, read, sha, write


SOURCE=ROOT/"depth_grasp_pilot50_third_retirement_frozen_refit_v01"
OUT=ROOT/"depth_grasp_pilot50_departure_before_refit_v02"
ALIGNED=ROOT/"depth_grasp_pilot50_opening_aligned_dit_v01/aligned"
EARLY=ROOT/"depth_grasp_pilot50_corrective_relative_dit_v03/capture"
LATE=ROOT/"depth_grasp_pilot50_late_corrective_dit_v01/capture"
FIT_KEYS=("validation_episode_ids","action_encoding","rebuilt_manifest_sha256","aligned_training_view_sha256",
          "corrective_training_view_sha256","late_corrective_training_view_sha256","next_row_training_view_sha256",
          "executed_supervision_steps","normalization_train_only")


def verify_refit(old, new, receipt, prior, additions, pose_sha, checkpoint_sha):
    ids=lambda rows:[r["job"]["id"] for r in rows]
    expected=ids(prior+additions)
    batches=(sum(r["frames"] for r in prior+additions)+15)//16
    if (not additions or old["training_episode_ids"]!=ids(prior)
            or any(new[k]!=old[k] for k in FIT_KEYS) or new["pose_corrective_view_sha256"]!=pose_sha
            or new["training_episode_ids"]!=expected or len(expected)!=len(set(expected))
            or set(expected)&set(old["validation_episode_ids"]) or receipt["epochs"]!=16
            or receipt["optimizer_updates"]!=16*batches or receipt["promoted"]
            or receipt["candidate_sha256"]!=checkpoint_sha):
        raise ValueError("Combined refit changed the prior cohort or lacks the exact verified updates")


def run_pipeline(out, *, run_stage, status, stopped):
    from align_depth_grasp_opening import read_aligned
    from audit_depth_grasp_current_recovery import seal_departure_candidates
    from audit_depth_grasp_rollout_comparison import audit
    from audit_depth_grasp_version_pairs import version_pairs
    from depth_grasp_corrective_view import read_recovery_views, read_supplemental_views, verify_combined_cohort
    from depth_grasp_target_anchor import digest
    from train_depth_grasp_rebuilt_dit import split

    before=SOURCE/"comparison"
    old_fit=SOURCE/"fit"
    result=audit(before,fit=old_fit)
    if not result["terminal"]:
        raise ValueError("Original 36-column comparison is not terminal")
    if result["counts"].get("learned_full_pass",0)==36:
        status("not_started",reason="Original policy independently passed every column")
        return
    old=read(old_fit/"protocol.json")
    previous=SOURCE/"training_view"
    _,base,val=split(RUN,BASE)
    aligned,a_sha=read_aligned(BASE,base,ALIGNED)
    recovery,e_sha,l_sha=read_recovery_views(BASE,aligned,val,EARLY,LATE)
    successors,n_sha,_,_=read_supplemental_views(BASE,aligned,val,recovery,next_root=previous)
    prior=aligned+recovery+successors
    verify_combined_cohort(old,prior,val)
    hashes=("aligned_training_view_sha256","corrective_training_view_sha256","late_corrective_training_view_sha256",
            "next_row_training_view_sha256")
    if (len(prior)!=103 or len(val)!=9 or tuple(old[k] for k in hashes)!=(a_sha,e_sha,l_sha,n_sha)
            or old["rebuilt_manifest_sha256"]!=digest(BASE/"training_manifest.json")):
        raise ValueError("Original 103/9 frozen training and held-out views changed")

    from collect_depth_grasp_pilot import REF
    urdf=Path(read(REF/"variant.json")["extended_robot_urdf"]).resolve(strict=True)
    plan=seal_departure_candidates(before,BASE,urdf,old_fit,"before",tool_fallback=True)
    selected=[r for r in plan["rows"] if r["status"]=="requires_physical_recheck"]
    if not selected:
        status("not_started",reason="No guarded pre-departure window in the sealed training roster")
        return
    if stopped():
        return
    capture=out/"capture"
    status("capturing_verified_predeparture_recovery",planned=len(selected),source=plan["checkpoint_sha256"])
    run_stage("align_depth_grasp_opening.py","--output",str(capture),"--pose-comparison",str(before),
              "--pose-fit",str(old_fit),"--pose-tool-fallback","--pose-departure-side","before",timeout=21600)
    sealed=read(capture/"finished.json")
    if (read(capture/"protocol.json")["source"]!=plan or sealed["attempted"]!=len(selected)
            or sealed["promoted"] or type(sealed["verified"]) is not int
            or not 0<=sealed["verified"]<=len(selected)):
        raise ValueError("Capture does not match the locked windows and replay plan")
    if not sealed["verified"]:
        status("not_started",reason="No correction passed uninterrupted three-row replay",capture=sealed)
        return
    same,next_sha,additions,pose_sha=read_supplemental_views(BASE,aligned,val,recovery,next_root=previous,pose_root=capture)
    if same!=successors or next_sha!=n_sha or len(additions)!=3*sealed["verified"]:
        raise ValueError("Training requires intact existing rows and complete, verified three-row additions")
    if stopped():
        return
    opts=["--aligned",str(ALIGNED),"--corrective",str(EARLY),"--late-corrective",str(LATE),
          "--next-row-corrective",str(previous),"--pose-corrective",str(capture)]
    fit=out/"fit"
    status("training_verified_predeparture_recovery",episodes=len(prior+additions),added=len(additions))
    run_stage("train_depth_grasp_rebuilt_dit.py","--residual-arm","--output",str(fit),*opts,timeout=21600)
    trained=read(fit/"finished.json")
    verify_refit(old,read(fit/"protocol.json"),trained,prior,additions,pose_sha,digest(fit/"latest.pt"))
    if stopped():
        return
    comparison=out/"comparison"
    status("validating_pure_policy_all_36",checkpoint=trained["candidate_sha256"])
    run_stage("evaluate_depth_grasp_rebuilt_scene.py","--output",str(comparison),"--prefix-dit",str(fit),*opts,timeout=21600)
    paired=version_pairs(before,comparison,old_fit=old_fit)
    if not paired["candidate_terminal"] or paired["candidate_checkpoint"]!=trained["candidate_sha256"] or paired["overlap"]!=36:
        raise ValueError("Exact candidate did not finish the original 36-column comparison")
    write(out/"same_start_comparison.json",paired)
    status("finished",capture=sealed,comparison=read(comparison/"finished.json"))


def worker():
    import fcntl
    from depth_grasp_target_anchor import digest

    if Path.cwd()!=OUT:
        raise ValueError("Worker must start in its dedicated output directory")
    check_volume(OUT)
    launch=read(OUT/"launch.json")
    token=os.environ["FORCE_OWNER_TOKEN"].encode()
    if (not token or launch["pid"]!=os.getpid() or launch["start_ticks"]!=identity(Path("/proc/self"))[1]
            or launch["owner_token_sha256"]!=sha(token) or launch["gpu"]!=0
            or launch["code_manifest_sha256"]!=digest(OUT/"code_hashes.json")):
        raise ValueError("Worker launch identity or source manifest changed")

    def status(phase,**fields):
        write(OUT/"status.json",dict(pid=os.getpid(),phase=phase,**fields))

    def stopped():
        if (OUT/"STOP").exists():
            status("not_started",reason="STOP requested before an independent stage")
            return True
        return False

    def ready():
        check_volume(OUT)
        check_frozen(OUT/"code",read(OUT/"code_hashes.json"))
        if (os.environ.get("CUDA_VISIBLE_DEVICES")!="0"
                or command("nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader")!=GPU_UUID
                or command("nvidia-smi","-i","0","--query-compute-apps=pid","--format=csv,noheader")):
            raise RuntimeError("GPU0 is not exclusively available; no processes interrupted")

    def run_stage(script,*args,timeout):
        ready()
        env=dict(os.environ,TMPDIR=str(OUT/"tmp"),XDG_CACHE_HOME=str(OUT/"tmp"),CUDA_CACHE_PATH=str(OUT/"tmp"))
        subprocess.run([str(PY),"-B","-u",str(OUT/"code"/script),"--run",str(RUN),"--rebuilt",str(BASE),*args],
                       cwd=OUT,env=env,check=True,timeout=timeout)

    try:
        with ExitStack() as stack:
            for lock in LOCKS:
                fcntl.flock(stack.enter_context(lock.open("rb")),fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not stopped():
                ready()
                run_pipeline(OUT,run_stage=run_stage,status=status,stopped=stopped)
    except Exception as exc:
        status("failed",reason=str(exc))
        raise


if __name__=="__main__":
    worker()
