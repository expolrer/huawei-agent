"""Read-only original-slot fit from archived upright RGB-D frames."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from short_bottle_upright_audit import read_views
from full_shelf_visual_probe import package_asset
from radial_pose import RadialProfile,cylindrical_body
from recovery import Rejected
from supported_center import can_home
from wine_landing29 import home_from_views
from shape_skill import profile_home_views


def run(root,assets):
    trials=json.loads((root/"full_shelf_visual_readback.json").read_bytes())["trials"]
    rows={}
    for trial in trials:
        case=trial["case"]
        sku={"cola":"CocaColaPETProxy","lit":"LitEnergyDrinkClassic"}.get(case,case)
        if sku in rows or not sku.isalnum():
            raise ValueError("ambiguous SKU")
        source=root/(case+"_tip")/"upright.npz"
        row=rows[sku]=dict(input_sha=hashlib.sha256(source.read_bytes()).hexdigest())
        before=read_views(source,np.array(trial["shelf_from_world"]))
        nominal=np.array(trial["nominal_box_shelf_m"])
        model=RadialProfile.from_glb(package_asset(assets,sku))
        row["method"]="barrel" if cylindrical_body(model) else "profile"
        try:
            if row["method"]=="barrel":
                # Reuse the two fixed camera estimator from the prior can protocol.
                bounds=can_home(before,nominal,model,dict(compound_transfer=True))
            else:
                bounds=home_from_views(profile_home_views(before),nominal,model,placement=True)
            center=np.mean(bounds,axis=1)
            if not np.isfinite(center).all() or center.shape!=(2,):
                raise ValueError("invalid center")
            row["xy_mm"]=np.round(center*1000,4).tolist()
        except Rejected as exc:
            row["rejected"]=str(exc)
    if len(rows)!=36:
        raise ValueError("incomplete inventory")
    return rows


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),allow_nan=False))
