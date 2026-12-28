"""Visual slot and deck checks shared by simulated side-rest trials."""
import numpy as np
from recovery import Rejected


def placement_error(bounds, pose):
    bounds = np.asarray(bounds,float)
    pose = np.asarray(pose,float)
    if (bounds.shape!=(2,2) or pose.shape!=(4,4) or not np.isfinite(bounds).all()
            or not np.isfinite(pose).all() or not np.all(bounds[:,1]>bounds[:,0])
            or not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-5,rtol=0)
            or np.linalg.det(pose[:3,:3])<.99999 or pose[2,2]<np.cos(np.deg2rad(.25))):
        raise Rejected("invalid level pose or slot")
    offset = pose[:2,3]-bounds.mean(axis=1)
    if (np.any(pose[:2,3]<bounds[:,0]) or np.any(pose[:2,3]>bounds[:,1])
            or np.any(abs(offset)>[.020,.010])):
        raise Rejected("placement outside original slot")
    return (offset*1000).tolist()


def original_slot(before,nominal,model):
    from shape_skill import placement_profile,profile_home_views
    from wine_landing29 import home_from_views,measured_deck
    from supported_center import can_home
    profile = placement_profile(model)
    record = dict(profile=profile,motion_authorized=False,compound_transfer=True)
    if profile["barrel"]:
        bounds = can_home(before,nominal,model,record)
    else:
        bounds = home_from_views(profile_home_views(before),nominal,model,placement=True)
    record.update(bounds_m=np.asarray(bounds).tolist(),
                  initial_deck=measured_deck(before,np.mean(bounds,axis=1),nominal[0,2]+.004))
    return record


def project_seat(before,live,nominal,model,pose,support,cell):
    """Project the support footprint without taking a simulation step."""
    from wine_landing29 import measured_deck,candidate_floor_heights,release_floor_gate
    record = original_slot(before,nominal,model)
    offset = placement_error(record["bounds_m"],pose)
    deck = float(nominal[0,2]+.004)
    if abs(deck-cell.floor)>.003:
        raise Rejected("unexpected deck height")
    current = measured_deck(live,pose[:2,3],deck)
    travel,_ = candidate_floor_heights(pose,deck,support,seek_support=True)
    goal = pose.copy()
    goal[2,3] -= travel
    footprint = release_floor_gate(goal,support,cell.front,deck)
    record.update(current_deck=current,offset_mm=offset,
                  drop_mm=float(travel*1000),support=footprint,
                  status="projected_only")
    return record


def survey(folder,project):
    import json
    from full_shelf_visual_probe import package_asset
    from short_bottle_upright_audit import read_views
    from radial_pose import RadialProfile
    from review_fallen_neighbors import verified_layout
    doc = json.loads((folder/"full_shelf_visual_readback.json").read_bytes())
    rows = doc["trials"]
    if doc["loaded_product_actors"]!=108 or len(rows)!=36 or len({tuple(t["slot"]) for t in rows})!=36:
        raise ValueError("expected complete shelf survey")
    output = {}
    for t in rows:
        name = t["case"]
        nominal = np.array(t["nominal_box_shelf_m"])
        slot,labels = verified_layout(project/"data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work",nominal)
        sku = labels[slot[:2]]
        if (sku!={"lit":"LitEnergyDrinkClassic","cola":"CocaColaPETProxy"}.get(name,name)
                or list(slot)!=t["slot"] or sku in output):
            raise ValueError("unexpected item or position")
        before = read_views(folder/(name+"_tip")/"upright.npz",np.array(t["shelf_from_world"]))
        model = RadialProfile.from_glb(package_asset(project/"shelf_recovery_assets_v01",sku))
        try:
            row = original_slot(before,nominal,model)
            residual = np.mean(row["bounds_m"],axis=1)-nominal[:,:2].mean(axis=0)
            output[sku] = dict(slot=slot,status="observed",profile=row["profile"],
                               delta_mm=(residual*1000).tolist(),deck=row["initial_deck"])
        except Rejected as exc:
            output[sku] = dict(slot=slot,status="rejected",reason=str(exc))
    return output


if __name__=="__main__":
    import json,sys
    from pathlib import Path
    print(json.dumps(survey(Path(sys.argv[1]),Path(sys.argv[2])),allow_nan=False))
