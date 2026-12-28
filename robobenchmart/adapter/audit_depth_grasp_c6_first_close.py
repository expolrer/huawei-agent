"""Evaluate where the first strong close falls in a C6 block on archived expert inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_depth_grasp_close_boundary import boundary
from audit_depth_grasp_mask_prefix_control import FEATURES, REFERENCE, SEEDS, RebuiltDiTPolicy, read, sha
from depth_grasp_contract import EXECUTION_CHUNK


def classify(grip, expected):
    grip=np.asarray(grip)
    if (grip.shape!=(EXECUTION_CHUNK,) or not np.isfinite(grip).all()
            or not 0<=expected<EXECUTION_CHUNK):
        raise ValueError("Invalid predicted prefix or expert onset")
    steps=np.flatnonzero(grip<-.5)
    if not len(steps):
        return "no_strong_close"
    first=int(steps[0])
    return "early" if first<expected else ("on_time" if first==expected else "late")


def run(folder,old,fit,out):
    torch.set_num_threads(1)
    prot=read(fit/"new_protocol.json")
    manifest=folder/"training_manifest.json"
    if (sha(fit/"new.pt")!=REFERENCE or read(fit/"new_finished.json")["candidate_sha256"]!=REFERENCE
            or len(prot["training_episode_ids"])!=97
            or sha(manifest)!="6ad4ccd6c3fc02dce6d796dae836abe729a89bdfbf82aebcc06d07dec839edd6"):
        raise ValueError("Unexpected checkpoint or cohort")
    model=RebuiltDiTPolicy(fit/"new.pt","cpu",prot["rebuilt_manifest_sha256"],prot["aligned_training_view_sha256"],
                          prot["corrective_training_view_sha256"],
                          expected_late_corrective_view=prot["late_corrective_training_view_sha256"],
                          expected_next_row_view=prot["next_row_training_view_sha256"])
    from collections import Counter,defaultdict
    counts=defaultdict(Counter)
    nominal=Counter()
    rows=[]
    for rec in read(manifest)["examples"]:
        job=rec["job"]
        if job["row"]!=1:
            continue
        files=[p for root in (folder,old) if (p:=root/Path(rec["file"]).name).is_file()]
        if len(files)!=1 or job["split"]!="train" or sha(files[0])!=rec["sha256"]:
            raise ValueError("Expected an authenticated first-row training recording")
        with np.load(files[0],allow_pickle=False) as f:
            features={k:f[k] for k in FEATURES}
            actions=f["action"]
        first=boundary(actions)
        tests=[]
        for offset in range(EXECUTION_CHUNK):
            start=first-offset
            obs={k:v[start:start+1] for k,v in features.items()}
            expert=actions[start:start+EXECUTION_CHUNK]
            if not (np.all(expert[:offset,7]>0) and np.all(expert[offset:,7]<-.5)):
                raise ValueError("Expected still-open and strong-close commands in the appropriate order")
            for seed in SEEDS:
                with torch.inference_mode():
                    pred=model.predict(obs,torch.Generator("cpu").manual_seed(seed))[:EXECUTION_CHUNK]
                category=classify(pred[:,7],offset)
                counts[offset][category]+=1
                if start%EXECUTION_CHUNK==0:
                    nominal[category]+=1
                tests.append(dict(offset=offset,query=start,nominal=start%EXECUTION_CHUNK==0,
                                  seed=seed,category=category,gripper=pred[:,7].tolist(),
                                  arm_rmse_at_expert_close_rad=float(np.sqrt(np.mean(
                                      (pred[offset,:7]-expert[offset,:7])**2)))))
        rows.append(dict(sku=job["sku"],sha256=rec["sha256"],expert_close_frame=first,tests=tests))
    if len(rows)!=13 or len({r["sku"] for r in rows})!=13 or sum(nominal.values())!=13*len(SEEDS):
        raise ValueError("Incomplete first-row schedule")
    report=dict(protocol="first_close_within_c6_teacher_blocks_v1",source_weights_sha256=REFERENCE,
                manifest_sha256=sha(manifest),driver_sha256=sha(Path(__file__)),commands_sent=0,
                scope="One frozen GT-mask teacher query per block; no action execution or sampling changes.",
                by_expert_close_offset=counts,nominal_origin_zero=nominal,rows=rows)
    with out.open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(dict(nominal=nominal,by_offset=dict(counts)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","old","fit","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    run(args.folder,args.old,args.fit,args.out)
