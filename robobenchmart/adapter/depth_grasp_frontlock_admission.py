"""Conservative identity check at acquisition, not a robot motion controller."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SlotEnvelope:
    diameter_m: float
    front_setback_m: float

    def __post_init__(self):
        if not (.035<=self.diameter_m<=.14 and 0<=self.front_setback_m<=.06):
            raise ValueError("Need a calibrated round-container slot envelope")

    def admit(self, centre_depth_m, confirmed_removed):
        # The inventory counter comes from a separate verified pick-and-exit handoff.
        # Never infer that a missing/occluded object is already retired.
        if type(confirmed_removed) is not int or confirmed_removed not in (0,1,2):
            return "unverified_inventory"
        if centre_depth_m is None or not math.isfinite(centre_depth_m):
            return "no_measurement"
        expected=self.front_setback_m+(confirmed_removed+.5)*self.diameter_m
        if abs(expected-centre_depth_m) > self.diameter_m*.25:
            return "inconsistent_with_unretired_front"
        return "depth_consistent"


def cold_start_contrast(predictions, envelope):
    """Always assume a freshly loaded three-deep slot; do NOT read the recorded row."""
    first=predictions[0]
    observed=first["fit_xy_radius_m"] if first["state"]=="observed" else None
    y=observed[1] if observed is not None else None
    return dict(first_observed_y_m=y,unknown_inventory=envelope.admit(y,None),
                full_slot_no_prior_exit=envelope.admit(y,0))


if __name__=="__main__":
    import argparse
    import hashlib
    import json
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument("predictions",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    raw=a.predictions.read_bytes()
    source=json.loads(raw)
    if source["protocol"]!="blind_trunk_frontlock_v1":
        raise ValueError("Expected fixed camera-only predictions")
    # Nominal product catalogue, not estimated from scored targets.
    envelopes={"SportsDrinkPET":SlotEnvelope(.076,.025),"TonicWaterCan":SlotEnvelope(.066,.025)}
    rows=[]
    for r in source["rows"]:
        result=cold_start_contrast(r["frames"],envelopes[r["sku"]])
        rows.append(dict(sku=r["sku"],archived_row_for_scoring=r["row"],**result))
    out=dict(protocol="cold_start_inventory_challenge_v1",source_sha256=hashlib.sha256(raw).hexdigest(),
             meaning="Counterfactual stale or unknown inventory at frame zero, not a live handoff or a new pick",
             commands_sent=0,rows=rows)
    with a.output.open("x",encoding="utf8") as f:
        json.dump(out,f,indent=2,allow_nan=False)
    print([(r["sku"],r["archived_row_for_scoring"],r["full_slot_no_prior_exit"]) for r in rows])
