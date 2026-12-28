"""Single-feature ablation in offline decoding. Counterfactual states are never commands."""
import argparse
from pathlib import Path
import numpy as np
import torch

from audit_depth_grasp_close_boundary import boundary
from audit_depth_grasp_mask_prefix_control import REFERENCE, FEATURES, SEEDS, RebuiltDiTPolicy, read, sha
from audit_depth_grasp_cross_view import write


def swap_opening(frame, other):
    if frame["state"].shape!=(1,8) or other["state"].shape!=(1,8):
        raise ValueError("Expected one measured seven-joint and single-finger state")
    obs=dict(frame,state=frame["state"].copy())
    if not np.isfinite(other["state"][0,7]):
        raise ValueError("Nonfinite opening")
    obs["state"][0,7]=other["state"][0,7]
    return obs


def run(folder,old,fit,out):
    torch.set_num_threads(1)
    prior=read(folder/"teacher_boundary97.json")
    prot=read(fit/"new_protocol.json")
    if (prior["protocol"]!="adjacent_teacher_closure_phase_v1" or prior["weights_sha256"]!=REFERENCE
            or sha(fit/"new.pt")!=REFERENCE or len(prior["rows"])!=13):
        raise ValueError("Unknown diagnostic or checkpoint")
    model=RebuiltDiTPolicy(fit/"new.pt","cpu",prot["rebuilt_manifest_sha256"],prot["aligned_training_view_sha256"],
                  prot["corrective_training_view_sha256"],expected_late_corrective_view=prot["late_corrective_training_view_sha256"],
                  expected_next_row_view=prot["next_row_training_view_sha256"])
    rows=[]
    recs={r["sha256"]:r for r in read(folder/"training_manifest.json")["examples"]}
    for row in prior["rows"]:
        rec=recs[row["source_sha256"]]
        paths=[root/Path(rec["file"]).name for root in (folder,old) if (root/Path(rec["file"]).name).exists()]
        if len(paths)!=1 or sha(paths[0])!=row["source_sha256"] or rec["job"]["row"]!=1:
            raise ValueError("Episode no longer matches")
        with np.load(paths[0],allow_pickle=False) as raw:
            t=boundary(raw["action"])
            if t!=row["first_strong_index"]:
                raise ValueError("Incorrect expert time")
            seq={k:raw[k][t:t+2] for k in FEATURES}
        pre,post=[{k:v[i:i+1] for k,v in seq.items()} for i in (0,1)]
        for seed in SEEDS:
            ref=[next(v["grip"] for v in row["outputs"] if v["seed"]==seed and v["offset"]==n) for n in (0,1)]
            scores={}
            for key,obs in (("pre",pre),("post",post),("pre_with_post_finger",swap_opening(pre,post)),
                            ("post_with_pre_finger",swap_opening(post,pre))):
                with torch.inference_mode():
                    g=model.predict(obs,torch.Generator("cpu").manual_seed(seed))[:6,7]
                if key in ("pre","post") and not np.allclose(g,ref[int(key=="post")],atol=1e-6,rtol=0):
                    raise ValueError("Baseline did not reproduce")
                scores[key]=g.tolist()
            rows.append(dict(sku=row["sku"],seed=seed,single_finger_motion_mm=float(1000*(post["state"][0,7]-pre["state"][0,7])),
                             prefixes=scores))
    stats={k:dict(first_open=sum(r["prefixes"][k][0]>0 for r in rows),
                  first_strong=sum(r["prefixes"][k][0]<-.5 for r in rows),
                  median_command=float(np.median([r["prefixes"][k][0] for r in rows])))
           for k in rows[0]["prefixes"]}
    write(out,dict(protocol="single_finger_crossed_observation_v1",rows=rows,stats=stats,
        baseline_sha256=sha(folder/"teacher_boundary97.json"),steps_sent=0,
        meaning="Only measured single-finger position changed; images, 7 actual joints, slot, weights, and paired noise fixed. No action or physical success inferred."))
    print(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("folder","old","fit","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.folder,a.old,a.fit,a.out)
