"""Describe predeclared first-row correction windows; never generate control labels."""
import argparse
import json
from pathlib import Path

import numpy as np
from audit_depth_grasp_successor_starts import grasp_transition
from depth_grasp_target_anchor import digest

WINDOWS={(2,3):138,(2,7):150,(2,9):132,(3,1):54,(3,4):60,(3,12):96,
         (4,4):78,(4,6):66,(4,8):36,(4,10):60,(4,11):30}


def relative(frame):
    return np.asarray(frame["measured_tcp_xyz"])-np.asarray(frame["target_xyz"])


def gaps(ref,frame):
    q,p=[np.asarray(s["measured_tcp_quat"]) for s in (ref,frame)]
    cos=abs(q@p)/(np.linalg.norm(q)*np.linalg.norm(p))
    return (float(np.linalg.norm(relative(ref)-relative(frame))*1000),
            float(np.degrees(2*np.arccos(np.clip(cos,0,1)))))


def audit(root):
    rows=[]
    for (level,column),window in WINDOWS.items():
        lane=f"level_{level}_column_{column:02}"
        a,b=[json.loads((root/g/(lane+".json")).read_text()) for g in ("geometry","learned")]
        ar,br=a["rows"][0],b["rows"][0]
        if (ar["initial_fingerprint"]!=br["initial_fingerprint"] or ar["actor"]!=br["actor"]
                or not a["completed_without_prior_row_disturbance"] or br["row"]!=1):
            raise ValueError("Unpaired physical start: "+lane)
        paths=[root/g/(lane+"_row_1_trace.json") for g in ("geometry","learned")]
        ex,model=[json.loads(p.read_text())["steps"] for p in paths]
        ex_hold=grasp_transition(ex)["first_confirmed_hold_step"]
        if not ex_hold:
            raise ValueError("No sustained clean reference hold: "+lane)
        ref=ex[ex_hold-1]
        trans=grasp_transition(model)
        prefix=[]
        for f in model:
            if not f["completed_guard_step"] or f["contacts"] or not f["event"]:
                break
            dx,angle=gaps(ref,f)
            prefix.append(dict(step=f["step"],mm=dx,deg=angle,grip=f["command_gripper"]))
        if not prefix or window>len(prefix):
            raise ValueError("Invalid correction window: "+lane)
        # Diagnostic pose neighbourhood only, never an online closing criterion.
        near=[x for x in prefix if x["mm"]<=15 and x["deg"]<=5]
        rows.append(dict(sku=a["sku"],lane=lane,window_step=window,window=prefix[window-1],
                         nearest_by_position=min(prefix,key=lambda f:f["mm"]),
                         near_count=len(near),near_while_open=sum(x["grip"]>0 for x in near),
                         first_near=near[0] if near else None,last_near=near[-1] if near else None,
                         expert_first_confirmed_hold=ex_hold,model=trans,stop=br.get("end_reason"),
                         trace_sha256=[digest(p) for p in paths]))
    return dict(protocol="first_close_pairs_diagnostic_v1",scope="11 preselected training columns, not a success rate",
                position_band_mm=15,angle_band_deg=5,source_checkpoint="5ca3e0ecf1cb30a98c48c0c914878eac994842e71735440f31e6e3af5a60130f",
                columns=len(rows),no_strong_close=sum(r["model"]["first_strong_close_step"] is None for r in rows),
                near_in_guarded_prefix=sum(bool(r["near_count"]) for r in rows),
                near_open=sum(bool(r["near_while_open"]) for r in rows),rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("evidence",type=Path)
    a=p.parse_args()
    result=audit(a.evidence)
    with (a.evidence/"first_close_pairs.json").open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print({k:v for k,v in result.items() if k!="rows"})
