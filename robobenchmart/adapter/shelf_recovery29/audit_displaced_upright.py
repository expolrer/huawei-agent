"""CPU replay of the displaced-upright classifier. No scene or arm commands."""
import json
import sys
from pathlib import Path
import numpy as np

from full_shelf_visual_probe import package_asset
from radial_pose import RadialProfile
from recovery import Rejected
from short_bottle_upright_audit import assess_after_contact,displaced_upright,read_views,recenter_precheck


def load_shift(path):
    with np.load(path,allow_pickle=False) as archive:
        def views(stage):
            return {name:tuple(archive[f"{stage}_{name}_{i}"] for i in range(4))
                    for name in ("head","right_head","wrist")}
        return (views("pre"),views("post"),archive["nominal"],archive["search"],
                RadialProfile(archive["z"],archive["radius"]))


def check(folder,assets):
    src=folder/"vision"/"BlackCoffeeCan_tip"
    before,after,nom,search,model=load_shift(src/"shift_views.npz")
    live=assess_after_contact(before,after,nom,search,model)
    proposed=recenter_precheck(live)
    # Access recorded motion only after the image-based estimate and goal are fixed.
    motion=json.loads((src/"visual_trial.json").read_bytes())["active_view"]["pad_cycle"]
    truth=motion["samples"][-1]["delta_m"][:2]
    error=float(np.linalg.norm(np.subtract(live["delta_m"],truth)))
    if not error<.001 or proposed["motion_authorized"]:
        raise ValueError("unverified displaced upright estimate")
    changed={}
    for key,(z,rgb,k,pose) in after.items():
        image=np.zeros_like(rgb)
        image[...,1]=255
        changed[key]=(z,image,k,pose)
    checks={}
    for label,view in (("stationary",before),("mixed",dict(after,right_head=before["right_head"])),
                       ("color_mismatch",changed),("missing",dict(head=after["head"]))):
        try:
            displaced_upright(before,view,nom,search,model)
        except Rejected as exc:
            checks[label]=str(exc)
        else:
            raise ValueError("unexpected classification: "+label)
    surveys={}
    for name in ("shapeFallSurvey29.I5ymGFX3","shapeMirror29.PnkxnIbr"):
        root=folder.parent/name/"vision"
        trials=json.loads((root/"full_shelf_visual_readback.json").read_bytes())["trials"]
        if len(trials)!=36 or len({t["case"] for t in trials})!=36:
            raise ValueError("incomplete survey")
        rejected={}
        for t in trials:
            case=t["case"]
            sku={"cola":"CocaColaPETProxy","lit":"LitEnergyDrinkClassic"}.get(case,case)
            profile=RadialProfile.from_glb(package_asset(assets,sku))
            def read(frame):
                return read_views(root/(case+"_tip")/(frame+".npz"),np.array(t["shelf_from_world"]),match_sensor=True)
            try:
                displaced_upright(read("upright"),read("disturbed_100"),np.array(t["nominal_box_shelf_m"]),
                                  np.array(t["search_box_shelf_m"]),profile)
            except Rejected as exc:
                rejected[case]=str(exc)
            else:
                raise ValueError("unexpected displaced upright: "+case)
        surveys[name]=rejected
    return dict(source=folder.name,fixture=motion["fixture"],position_error_mm=error*1000,
                estimate=live,proposed=proposed,controls=checks,surveys=surveys)


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1]),Path(sys.argv[2])),allow_nan=False))
