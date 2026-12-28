"""Count actual diffusion and executed-prefix supervision by recorded phase."""

import argparse
import json
from pathlib import Path

import numpy as np

from align_depth_grasp_opening import read_aligned
from depth_grasp_contract import ACTION_HORIZON, EXECUTION_CHUNK
from depth_grasp_corrective_view import read_recovery_views
from depth_grasp_recovery_prefix import LATE_EPISODE_OFFSET
from depth_grasp_target_anchor import digest, load
from train_depth_grasp_rebuilt_dit import split


PHASES=("approach","closure","withdrawal","stable_clear")


def label_coverage(phase, action):
    phase=np.asarray(phase)
    action=np.asarray(action)
    n=len(phase)
    if (phase.shape!=(n,) or action.shape!=(n,8) or not np.isfinite(action).all()
            or set(phase)!=set(range(len(PHASES))) or np.any(np.diff(phase.astype(int))<0)):
        raise ValueError("Invalid synchronized command labels or phase order")
    g=action[:,7]
    if np.any(np.abs(g)>1.):
        raise ValueError("Gripper cannot exceed its recorded command limits")
    answer={"frames":n}
    ticks=np.arange(n)
    close=int(np.flatnonzero(phase==1)[0])
    for name,window in (("full_horizon",ACTION_HORIZON),("executed_prefix",EXECUTION_CHUNK)):
        weights=np.minimum(ticks+1,window)
        if weights.sum()!=sum(min(window,n-i) for i in ticks):
            raise AssertionError("Short padding was counted as supervised")
        suffix=phase>=2
        answer[name]=dict(rows_total=int(weights.sum()),phase_rows=np.bincount(phase,weights,minlength=4).astype(int).tolist(),
            first_close_action_rows=int(weights[close]),
            hold_full_close_rows=int(np.sum(weights[suffix & (g<=-.99)])),
            hold_positive_grip_rows=int(np.sum(weights[suffix & (g>0)])))
    return answer


def summarize(rows):
    out=dict(episodes=len(rows),frames=sum(v["frames"] for v in rows))
    for name in ("full_horizon","executed_prefix"):
        vals=[r[name] for r in rows]
        out[name]={key:(np.sum([v[key] for v in vals],axis=0,dtype=int).tolist()
                         if key=="phase_rows" else sum(v[key] for v in vals)) for key in vals[0]}
        out[name]["phase_rows"]=dict(zip(PHASES,out[name]["phase_rows"],strict=True))
    return out


def audit(run, rebuilt, aligned, early, late, fit):
    _, base, val=split(run,rebuilt)
    base, aligned_hash=read_aligned(rebuilt,base,aligned)
    other, early_hash, late_hash=read_recovery_views(rebuilt,base,val,early,late)
    fit_protocol=load(fit/"protocol.json")
    fit_receipt=load(fit/"finished.json")
    if (fit_receipt["promoted"] or fit_protocol["aligned_training_view_sha256"]!=aligned_hash
            or fit_protocol["corrective_training_view_sha256"]!=early_hash
            or fit_protocol["late_corrective_training_view_sha256"]!=late_hash
            or fit_protocol["training_episode_ids"]!=[r["job"]["id"] for r in base+other]
            or fit_protocol["validation_episode_ids"]!=[r["job"]["id"] for r in val]
            or fit_receipt["candidate_sha256"]!=digest(fit/"latest.pt")):
        raise ValueError("Label audit does not correspond to the sealed fit")
    groups={"base":[], "early":[], "late":[]}
    for records, name in ((base,"base"),(other,"additional")):
        for rec in records:
            label=name if name!="additional" else ("late" if rec["job"]["id"]>=LATE_EPISODE_OFFSET else "early")
            with np.load(rec["file"],allow_pickle=False) as data:
                counts=label_coverage(data["phase"],data["action"])
            if counts["frames"]!=rec["frames"]:
                raise ValueError("Unexpected length of a replay-certified episode")
            groups[label].append(counts)
    return dict(weight_sha256=fit_receipt["candidate_sha256"],phase_distribution={k:summarize(v) for k,v in groups.items()},
                combined=summarize([r for group in groups.values() for r in group]),
                validation_episodes_excluded=len(val),retrained=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("run","rebuilt","aligned","early","late","fit"):
        p.add_argument("--"+key,type=Path,required=True)
    print(json.dumps(audit(**vars(p.parse_args())),indent=2))
