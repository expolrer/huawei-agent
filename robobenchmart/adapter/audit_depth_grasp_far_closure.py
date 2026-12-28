"""Audit a target-distance veto, not a close trigger, on held-column-out observations."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_depth_grasp_close_readiness import episode
from depth_grasp_target_anchor import digest, load
from verify_depth_grasp_lane_evidence import corrected_scene_training_gate


PROTOCOL="far_closure_observation_veto_audit_v1"
SAFETY_MARGIN_M=.030


def distances(feature):
    # The first three channels are the visible depth-mask median in the
    # measured tool coordinate frame; no simulator instance origin is used.
    return np.linalg.norm(np.asarray(feature,dtype=float)[:,:3],axis=1)


def observe(distance_m, max_measured_close_m):
    if not np.isfinite(max_measured_close_m) or max_measured_close_m<=0.:
        raise ValueError("A physical close envelope needs verified finite observations")
    if not np.isfinite(distance_m) or distance_m<0.:
        return "unknown_depth"
    return "outside_close_envelope" if distance_m>max_measured_close_m else "not_vetoed"


def score_folds(episodes,margin=SAFETY_MARGIN_M):
    if not np.isfinite(margin) or margin<0.:
        raise ValueError("Invalid fixed visibility margin")
    groups=sorted({e["group"] for e in episodes})
    if len(groups)<2:
        raise ValueError("Whole-column validation needs separate lanes")
    result=[]
    for group in groups:
        other=[e for e in episodes if e["group"]!=group]
        close=np.asarray([e["distance"][e["close"]] for e in other],dtype=float)
        close=close[np.isfinite(close)&(close>0.)]
        if not len(close):
            raise ValueError("No trusted close observations outside the left-out column")
        upper=float(close.max()+margin)
        for trial in (e for e in episodes if e["group"]==group):
            n=trial["close"]
            d=trial["distance"]
            if n<24 or len(d)!=n+1:
                raise ValueError("Missing synchronized approach and closure observation")
            flags=[observe(value,upper) for value in d]
            result.append(dict(group=group,actor=trial["actor"],sku=trial["sku"],row=trial["row"],
                  fit_columns=len(groups)-1,usable_fit_close_observations=len(close),close_upper_m=upper,
                  recorded_close_step=n,recorded_close_distance_m=float(d[n]) if np.isfinite(d[n]) else None,
                  recorded_close_state=flags[n],early_approach=dict(Counter(flags[2:n-17])),
                  last_open_window=dict(Counter(flags[n-6:n]))))
    return result


def audit(rebuilt):
    collection=rebuilt/"collection"
    source=rebuilt/"training_manifest.json"
    manifest=load(source)
    protocol=load(collection/"protocol.json")
    done=load(collection/"finished.json")
    reference=manifest["examples"]
    eligible,cols,coverage=corrected_scene_training_gate(reference,protocol["excluded_validation_columns"])
    if (not eligible or cols!=done["verified"] or coverage!=manifest["layer_coverage"]
            or manifest["capture_protocol_sha256"]!=digest(collection/"protocol.json")):
        raise ValueError("Expected independently replayed admitted training sequences")
    data=[]
    for r in reference:
        entry=episode(r,collection)
        data.append(dict(entry,distance=distances(entry["features"])))
    summary=score_folds(data)
    return dict(protocol=PROTOCOL,manifest_sha256=digest(source),held_columns=cols,episodes=len(summary),
                fixed_margin_m=SAFETY_MARGIN_M,physical_actions_executed=0,only_training_cohort=True,
                closure_decisions=dict(Counter(x["recorded_close_state"] for x in summary)),
                early_approach=dict(sum((Counter(x["early_approach"]) for x in summary),Counter())),
                last_open_window=dict(sum((Counter(x["last_open_window"]) for x in summary),Counter())),
                per_episode=summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuilt",type=Path,required=True)
    print(json.dumps(audit(**vars(parser.parse_args())),indent=2))
