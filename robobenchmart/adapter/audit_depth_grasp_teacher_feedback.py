"""Measure how much matched closed-loop error persists on expert observations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_target_anchor import digest, load
from train_depth_grasp_rebuilt_dit import RebuiltDiTPolicy


WINDOW_STARTS = (0,6,12,24,42,54)
SEEDS = (1729,1730,1731,1732)
PHASE_SEEDS = SEEDS[:2]
LATE_APPROACH_SEEDS = (3101,3102)


def rate_limited(actions, before, limit=.9/20):
    commands=[]
    q=np.asarray(before,dtype=float)
    for action in actions:
        q=q+np.clip(action-q,-limit,limit)
        commands.append(q)
    return np.asarray(commands)


def phase_windows(phase):
    phase=np.asarray(phase)
    if phase.ndim!=1 or set(phase)!={0,1,2,3} or np.any(np.diff(phase.astype(int))<0):
        raise ValueError("Expected one ordered approach/close/exit/clear sequence")
    close,exit,clear=(int(np.flatnonzero(phase==label)[0]) for label in (1,2,3))
    n=EXECUTION_CHUNK
    if close<n or exit-close<n or clear-exit<2*n:
        raise ValueError("Need complete non-padded phase-transition windows")
    return {"before_close":close-n,"first_close":close,"first_exit":exit,"continued_exit":exit+n}


def scored_window(predicted, reference, before, arm_limits):
    n=EXECUTION_CHUNK
    predicted=np.asarray(predicted,dtype=float)
    if (reference.shape!=(n,8) or predicted.ndim!=2 or predicted.shape[0]<n or predicted.shape[1]!=8
            or not np.isfinite(predicted).all() or not np.isfinite(reference).all()):
        raise ValueError("Expected finite decoded commands and exact reference prefix")
    decoded=predicted[:n]
    arm=rate_limited(np.clip(decoded[:,:7],arm_limits[:,0],arm_limits[:,1]),before)
    grip=np.clip(decoded[:,7],-1.,1.)
    return dict(arm_command_mae_rad=float(np.abs(arm-reference[:,:7]).mean()),
                gripper_command_mae=float(np.abs(grip-reference[:,7]).mean()),
                first_reference_gripper=float(reference[0,7]),first_predicted_gripper=float(grip[0]),
                predicted_open_on_close=int(np.count_nonzero((reference[:,7]<=-.99)&(grip>0.))),
                full_close_reference_ticks=int(np.count_nonzero(reference[:,7]<=-.99)),
                strong_close_predicted_ticks=int(np.count_nonzero(grip<-.5)),
                strong_close_reference_ticks=int(np.count_nonzero(reference[:,7]<-.5)),
                predicted_gripper_range=[float(grip.min()),float(grip.max())])


def audit_phase_transitions(rebuilt, aligned, fits, skus, urdf):
    """Decode fixed noise on certified observations; never advance the simulator."""
    from align_depth_grasp_opening import read_aligned
    torch.set_num_threads(1)
    manifest=rebuilt/"training_manifest.json"
    records,view=read_aligned(rebuilt,load(manifest)["examples"],aligned)
    models=[]
    first=None
    lock=("training_episode_ids","validation_episode_ids","action_encoding","executed_supervision_steps",
          "rebuilt_manifest_sha256","aligned_training_view_sha256")
    for root in fits:
        p=load(root/"protocol.json")
        f=load(root/"finished.json")
        sha=digest(root/"latest.pt")
        if (p["training_episode_ids"]!=[x["job"]["id"] for x in records] or p.get("corrective_training_view_sha256")
                or p.get("joint_velocity_protocol") or p.get("late_corrective_training_view_sha256")
                or p["rebuilt_manifest_sha256"]!=digest(manifest) or p["aligned_training_view_sha256"]!=view
                or sha!=f["candidate_sha256"] or f["promoted"]):
            raise ValueError("Teacher transitions require exact, unchanged original training cohort")
        locked=tuple(p[k] for k in lock)
        if first is None:
            first=locked
        elif first!=locked:
            raise ValueError("Teacher transition fits use different data or action supervision")
        model=RebuiltDiTPolicy(root/"latest.pt","cpu",digest(manifest),view,
            expected_target_observation=bool(p.get("target_observation_protocol")))
        models.append((root.parent.name,sha,model))
    return query_teacher_windows(rebuilt,records,models,skus,urdf)


def approach_windows(phase):
    windows=phase_windows(phase)
    if 42+EXECUTION_CHUNK>windows["first_close"]:
        raise ValueError("A fixed approach window would overlap expert closure")
    return dict(first_6=0,after_first_12=12,approach_42=42,**windows)


def query_teacher_windows(rebuilt, records, models, skus, urdf, *, include_approach=False, seeds=PHASE_SEEDS,
                          window_names=None):
    from audit_depth_grasp_late_recovery import read_limits
    from depth_grasp_target_observation import KEYS as target_inputs

    by_sku={x["job"]["sku"]:x for x in records if x["job"]["row"]==1}
    skus=tuple(by_sku) if skus is None else skus
    if not models or not skus or len(set(skus))!=len(skus) or not set(skus).issubset(by_sku):
        raise ValueError("Need fixed, unique training product names and at least one fit")
    report=[]
    for sku in skus:
        rec=by_sku[sku]
        path=Path(rec["file"])
        if not path.is_relative_to(rebuilt/"collection") or digest(path)!=rec["sha256"]:
            raise ValueError("First-row source does not match the certified archive")
        with np.load(path,allow_pickle=False) as src:
            arrays={k:src[k] for k in src.files if k in {"state","slot_in_arm",*target_inputs}
                    or k.endswith("_fused_mm") or "_valid_" in k}
            actions=src["action"][:,:8]
            windows=(approach_windows if include_approach else phase_windows)(src["phase"])
        if window_names is not None:
            if not window_names or len(set(window_names))!=len(window_names) or not set(window_names)<=windows.keys():
                raise ValueError("Expected unique windows from the certified trajectory")
            windows={name:windows[name] for name in window_names}
        limits=read_limits(urdf,rec["joint_names"])
        for name,start in windows.items():
            before=actions[start-1,:7] if start else arrays["state"][0,:7]
            frame={k:v[start:start+1] for k,v in arrays.items()}
            ref=actions[start:start+EXECUTION_CHUNK]
            for model_name,sha,model in models:
                for seed in seeds:
                    raw=model.predict(frame,torch.Generator("cpu").manual_seed(seed))
                    report.append(dict(sku=sku,phase=name,frame=start,seed=seed,fit=model_name,weight_sha256=sha,
                                       **scored_window(raw,ref,before,limits)))
    return dict(expert_observations_only=True,sim_commands_executed=0,seeds=seeds,
                urdf_sha256=digest(urdf),windows=report)


def audit_late_approach_pair(rebuilt, aligned, dataset_run, early_capture, fits, urdf):
    """Compare sealed late recovery and handoff fits on all original first rows."""
    from align_depth_grasp_opening import read_aligned
    from audit_depth_grasp_live_handoff import compare_archived
    from depth_grasp_action_encoding import OBSERVED_RELATIVE
    from depth_grasp_corrective_view import read_recovery_views
    from depth_grasp_recovery_prefix import LATE_COLLECTION, LATE_HANDOFF_COLLECTION
    from train_depth_grasp_rebuilt_dit import split

    if len(fits)!=2:
        raise ValueError("Expected the original late fit followed by the handoff fit")
    torch.set_num_threads(1)
    _,original,validation=split(dataset_run,rebuilt)
    records,view=read_aligned(rebuilt,original,aligned)
    rebuilt_sha=digest(rebuilt/"training_manifest.json")
    validation_ids=[r["job"]["id"] for r in validation]
    models=[]
    summaries=[]
    shared=None
    for path,mode in zip(fits,(LATE_COLLECTION,LATE_HANDOFF_COLLECTION),strict=True):
        capture=path.parent/"capture"
        if load(capture/"protocol.json")["protocol"]!=mode:
            raise ValueError("Late reference and recorded-handoff fits were swapped or changed")
        extra,early,late=read_recovery_views(rebuilt,records,validation,early_capture,capture)
        p=load(path/"protocol.json")
        f=load(path/"finished.json")
        sha=digest(path/"latest.pt")
        ids=[r["job"]["id"] for r in records+extra]
        lock=dict(training_episode_ids=ids,validation_episode_ids=validation_ids,
                  rebuilt_manifest_sha256=rebuilt_sha,aligned_training_view_sha256=view,
                  corrective_training_view_sha256=early,action_encoding=OBSERVED_RELATIVE,
                  executed_supervision_steps=EXECUTION_CHUNK)
        if (any(p.get(k)!=v for k,v in lock.items()) or p["late_corrective_training_view_sha256"]!=late
                or set(ids).intersection(validation_ids) or f["epochs"]!=16 or f["promoted"]
                or f["optimizer_updates"]<=0 or f["candidate_sha256"]!=sha):
            raise ValueError("Fit does not match the original split and physically verified recovery data")
        if shared is None:
            shared=lock
        elif lock!=shared:
            raise ValueError("Paired fits do not preserve the same example identities and supervision")
        summaries.append(load(capture/"summary.json"))
        model=RebuiltDiTPolicy(path/"latest.pt","cpu",rebuilt_sha,view,
            expected_corrective_view=early,expected_late_corrective_view=late)
        models.append((path.parent.name,sha,model))
    for old,new in zip(*summaries,strict=True):
        compare_archived(old,new)
    return query_teacher_windows(rebuilt,records,models,None,urdf,include_approach=True,seeds=LATE_APPROACH_SEEDS)


def audit(rebuilt, run, aligned=None):
    torch.set_num_threads(1)
    root=run/"comparison"
    fit=run/"fit"
    protocol=load(root/"protocol.json")
    trained=load(fit/"finished.json")
    file_hash=digest(fit/"latest.pt")
    if file_hash!=protocol["checkpoint_sha256"] or file_hash!=trained["candidate_sha256"]:
        raise ValueError("Closed loop and checkpoint do not share the same weight digest")
    manifest=rebuilt/"training_manifest.json"
    train=load(manifest)["examples"]
    view_args=()
    if aligned is not None:
        from align_depth_grasp_opening import read_aligned
        train, view = read_aligned(rebuilt,train,aligned)
        if protocol.get("aligned_training_view_sha256")!=view:
            raise ValueError("The aligned view differs from the deployed diagnostic checkpoint")
        view_args=(view,)
    elif protocol.get("aligned_training_view_sha256") is not None:
        raise ValueError("Missing the recorded opening-aligned training view")
    model=RebuiltDiTPolicy(fit/"latest.pt","cpu",digest(manifest),*view_args)
    eligible={(r["job"]["level"],r["job"]["column"]):r for r in train if r["job"]["row"]==1}
    samples=defaultdict(list)
    evidence=[]
    setup_rejections=[]
    for row in load(root/"summary.json"):
        key=row["level"],row["column"]
        if key not in eligible:
            continue
        name=f"level_{key[0]}_column_{key[1]:02d}.json"
        paths=[root/"geometry",root/"learned"]
        trials=[load(d/name) for d in paths]
        if not all(t["rows"] for t in trials):
            setup_rejections.append(row["sku"])
            continue
        a,b=(r["rows"][0] for r in trials)
        if (a["actor"]!=b["actor"] or a["actor"]!=eligible[key]["job"]["actor"]
                or a["initial_fingerprint"] is None or a["initial_fingerprint"]!=b["initial_fingerprint"]):
            setup_rejections.append(row["sku"])
            continue
        g,l=(load(d/p["trace"]) for d,p in zip(paths,(a,b),strict=True))
        if any(x["preparation"] for x in (g,l)):
            raise ValueError("The first row must have no separate approach preparation")
        g,l=g["steps"],l["steps"]
        rec=eligible[key]
        path=Path(rec["file"])
        if digest(path)!=rec["sha256"]:
            raise ValueError("Training reference bytes changed")
        keep=[]
        with np.load(path,allow_pickle=False) as source:
            if not np.array_equal(np.asarray(g[0]["command_arm"],dtype=np.float32),source["action"][0,:7]):
                raise ValueError("Capture lacks the matching first reference command")
            arrays={k:source[k] for k in source.files if k in {"state","slot_in_arm","head_mask"}
                    or k.endswith("_fused_mm") or "_valid_" in k}
            ref=source["action"][:,:7]
            for t in WINDOW_STARTS:
                end=t+EXECUTION_CHUNK
                if (len(g)<end or len(l)<end or not all(f["completed_guard_step"] for f in g[:end]+l[:end])):
                    continue
                reference=ref[t:end]
                saved=np.asarray([f["command_arm"] for f in g[t:end]],dtype=np.float32)
                if not np.array_equal(saved,reference):
                    raise ValueError("The requested expert window is not the saved training action sequence")
                current=np.asarray([f["command_arm"] for f in l[t:end]],dtype=float)
                observation={k:v[t:t+1] for k,v in arrays.items()}
                before=arrays["state"][0,:7] if t==0 else ref[t-1]
                predicted=np.asarray([rate_limited(model.predict(observation,torch.Generator("cpu").manual_seed(s))[:EXECUTION_CHUNK,:7],before)
                                      for s in SEEDS])
                offline=float(np.abs(predicted-reference).mean())
                online=float(np.abs(current-reference).mean())
                samples[t].append([offline,online])
                keep.append(dict(start=t,teacher_observation_command_mae_rad=offline,closed_loop_command_mae_rad=online))
        evidence.append(dict(sku=row["sku"],matched_exact_eval_start=True,source_episode_sha256=rec["sha256"],windows=keep))
    common=[e for e in evidence if len(e["windows"])==len(WINDOW_STARTS)]
    return dict(checkpoint_sha256=file_hash,training_observation_diagnostic_only=True,sim_commands_executed=0,
                same_step_count_within_each_pair=True,cpu_noise_seeds=SEEDS,eval_setup_rejections=setup_rejections,
                windows={t:dict(cases=len(x),means_teacher_closed_loop=np.mean(x,axis=0).tolist()) for t,x in sorted(samples.items())},
                common_all_windows=len(common),
                common_means={t:np.mean([[e["windows"][i][k] for k in
                            ("teacher_observation_command_mae_rad","closed_loop_command_mae_rad")] for e in common],axis=0).tolist()
                              for i,t in enumerate(WINDOW_STARTS)} if common else {},
                evidence=evidence)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuilt",type=Path,required=True)
    p.add_argument("--run",type=Path)
    p.add_argument("--aligned",type=Path)
    p.add_argument("--phase-fit",type=Path,action="append")
    p.add_argument("--late-fit",type=Path,action="append",help="Original late fit then recorded-handoff fit")
    p.add_argument("--dataset-run",type=Path)
    p.add_argument("--early-capture",type=Path)
    p.add_argument("--urdf",type=Path)
    p.add_argument("--sku",action="append")
    args=p.parse_args()
    if not args.late_fit and (args.dataset_run is not None or args.early_capture is not None):
        p.error("--dataset-run and --early-capture are for the late pair audit")
    if args.late_fit:
        if (not all((args.aligned,args.urdf,args.dataset_run,args.early_capture)) or len(args.late_fit)!=2
                or any((args.phase_fit,args.run,args.sku))):
            p.error("Late pair audit needs --aligned, --urdf, --dataset-run, --early-capture and two --late-fit")
        report=audit_late_approach_pair(args.rebuilt,args.aligned,args.dataset_run,args.early_capture,args.late_fit,args.urdf)
    elif args.phase_fit:
        if args.aligned is None or args.urdf is None or args.run is not None:
            p.error("Phase audit needs --aligned, --urdf and one or more --phase-fit; omit --run")
        report=audit_phase_transitions(args.rebuilt,args.aligned,args.phase_fit,args.sku,args.urdf)
    else:
        if args.run is None or args.urdf is not None or args.sku is not None:
            p.error("Trajectory audit needs --run; --urdf and --sku are for the phase audit")
        report=audit(args.rebuilt,args.run,args.aligned)
    print(json.dumps(report,indent=2))
