"""Read-only contact audit for the full shelf's fixed lateral disturbance."""
from collections import Counter
from pathlib import Path
import json
import math


def heel_sweep(vertices, sign, deg):
    """Idealized lateral pivot: stationary bottom edge in XY, lowest point on deck."""
    import numpy as np
    if sign not in (-1,1) or not 0<=deg<=90 or not np.isfinite(vertices).all():
        raise ValueError("invalid lateral sweep")
    z0=vertices[:,2].min()
    heel=sign*np.max(sign*vertices[vertices[:,2]<=z0+.001,0])
    angle=math.radians(sign*deg)
    c,s=math.cos(angle),math.sin(angle)
    r=np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
    shift=np.array([heel*(1-c)-s*z0,0.,z0-(vertices@r[2]).min()])
    return r,shift


def lateral_geometry(scene,assets,*,sliding_bottles=False):
    """Read-only rendered mesh diagnostic. No robot or contact dynamics are inferred."""
    import fcl
    import numpy as np
    import trimesh
    from full_shelf_visual_probe import package_asset
    graph=json.loads(next(scene.glob("pick*json")).read_bytes())["graph"]
    meshes,slots={},{}
    for parent,name,data in graph:
        sku,_,level,column,row=name.rsplit(":",4)
        sku=sku.rsplit(".",1)[-1]
        slot=int(level),int(column),int(row)
        if parent!="world" or slot in slots:
            raise ValueError("unexpected shelving layout")
        if sku not in meshes:
            path=scene/"bottles"/(sku+".glb")
            m=trimesh.load(path if path.exists() else package_asset(assets,sku),force="mesh")
            model=fcl.BVHModel()
            model.beginModel(len(m.faces),len(m.vertices))
            model.addSubModel(np.asarray(m.vertices,float),np.asarray(m.faces,np.int32))
            model.endModel()
            meshes[sku]=model,np.asarray(m.vertices,float)
        model,v=meshes[sku]
        pose=np.array(data["matrix"],float)
        # Match prepare_rear_gap, which applies after the scene graph is loaded.
        pose[1,3]+=.003*slot[2]
        obj=fcl.CollisionObject(model,fcl.Transform(pose[:3,:3].copy(),pose[:3,3].copy()))
        slots[slot]=(sku,obj,pose)
    if len(meshes)!=36 or len(slots)!=108:
        raise ValueError("expected 36 columns on the complete shelf")
    for slot,(sku,_,pose) in sorted(slots.items()):
        if slot[2]:
            continue
        model,v=meshes[sku]
        moving=fcl.CollisionObject(model)
        if not np.allclose(pose[:3,:3],np.eye(3),atol=1e-6):
            raise ValueError("unexpected front yaw")
        if sliding_bottles:
            if sku in ("SakeBottle","PearCiderBottle","AmberLagerBottle"):
                for sign in (-1,1):
                    for dy in (0,-10):
                        for x in range(96,155,8):
                            hit=None
                            for deg in range(0,91,2):
                                r,delta=heel_sweep(v,sign,deg)
                                delta[:2]=np.array([-sign*x,dy])*.001*np.sin(np.deg2rad(deg))
                                moving.setTransform(fcl.Transform(r,pose[:3,3]+delta))
                                hit=next((other for other,(_,fixed,_) in slots.items()
                                          if other!=slot and other[0]==slot[0] and fcl.collide(
                                              moving,fixed,fcl.CollisionRequest(),fcl.CollisionResult())),None)
                                if hit is not None:
                                    break
                            yield dict(sku=sku,sign=sign,dy_mm=dy,reverse_mm=x,
                                       first_contact_deg=deg if hit else None,other=hit)
            continue
        for sign in (-1,1):
            hits={}
            for deg in range(91):
                r,delta=heel_sweep(v,sign,deg)
                moving.setTransform(fcl.Transform(r,pose[:3,3]+delta))
                for other,(_,fixed,_) in slots.items():
                    if other==slot or other[0]!=slot[0] or other in hits:
                        continue
                    if fcl.collide(moving,fixed,fcl.CollisionRequest(),fcl.CollisionResult()):
                        if deg==0:
                            raise ValueError(("initial mesh overlap",sku,other))
                        hits[other]=deg
            yield dict(sku=sku,sign=sign,height_mm=round(1000*np.ptp(v[:,2]),2),
                       first_neighbor_deg=min((d for k,d in hits.items() if k[1]!=slot[1]),default=None),
                       first_rear_deg=min((d for k,d in hits.items() if k[1]==slot[1]),default=None))


def relation(pair):
    try:
        slots = [tuple(map(int, name.rsplit(":", 3)[1:])) for name in pair]
        a, b = slots
        if len(a) != 3 or len(b) != 3 or a == b or a[0] != b[0]:
            return "other"
        return "rear" if a[1] == b[1] else "adjacent"
    except ValueError:
        return "other"


def inspect_trial(trial, root):
    view = trial.get("active_view") or {}
    folder = root / (trial["case"] + "_tip")
    if trial.get("disturbance_source") != "external_impulse":
        return "incomplete"
    if view.get("status") == "front_identity_unresolved":
        physical = json.loads((folder / "disturbance_contacts.json").read_bytes())
        surface = json.loads((folder / "surface_contacts.json").read_bytes())
        if (physical["steps"] == surface["steps"] == 800 and surface["tests"]
                and view.get("approach_commands") == view.get("closure_commands") == 0):
            kinds = {relation(row["pair"]) for row in physical["hits"] if row["kind"]=="target_stock"}
            if kinds:
                return "+".join(sorted(kinds))
        return "incomplete"
    audit = view.get("contact_verdict", {})
    surface = audit.get("surface", {})
    if (trial.get("disturbance_source") != "external_impulse"
            or view.get("arm_commands") != 0 or audit.get("steps") != 0
            or audit.get("disturbance_steps") != 800 or surface.get("steps") != 800
            or not surface.get("tests") or audit.get("initial_collisions") is None
            or "disturbance_collisions" not in audit or "hits" not in surface):
        return "incomplete"
    kinds = {relation(row["pair"]) if row["kind"] == "target_stock" else "other"
             for row in audit["disturbance_collisions"]}
    if audit["initial_collisions"]:
        kinds.add("persisting")
    if kinds:
        return "+".join(sorted(kinds))
    return "mesh_only" if surface["hits"] else "clear"


def below_deck(trial, folder):
    """Offline evidence only: even the highest point is below the source deck."""
    path = folder / "posthoc_geometry.json"
    if not path.exists():
        # A veto before motion also skips mesh export. The root lies in the
        # upright bounds, so even arbitrary rotation cannot exceed the diagonal.
        samples=trial.get("samples",[])
        if not samples or samples[-1].get("tick")!=100:
            return None
        position=samples[-1].get("target_root_shelf_m")
        bounds=trial.get("nominal_box_shelf_m")
        if (position is not None and len(position)==3 and bounds and len(bounds)==2
                and all(len(x)==3 for x in bounds) and all(math.isfinite(x) for x in position)
                and all(math.isfinite(a) and math.isfinite(b) and b>a for a,b in zip(*bounds))
                and position[2]+math.dist(*bounds)<bounds[0][2]):
            return True
        return None
    data = json.loads(path.read_bytes())
    z = data["poses"][data["target"]][2]
    top = max(sum(a*b for a,b in zip(z[:3],point,strict=True)) + z[3]
              for part in data["parts"] for point in part)
    return top < trial["nominal_box_shelf_m"][0][2]


def mirrored_pair(a,b):
    if (any(a[k]!=b[k] for k in ("case","slot","nominal_box_shelf_m"))
            or a["station"]["trace_sha256"]!=b["station"]["trace_sha256"]):
        return False
    left,right=a["imposed_disturbance"],b["imposed_disturbance"]
    if len(left)!=1 or len(right)!=1:
        return False
    x,y=left[0],right[0]
    if any(r["tick"]!=1 or r["calibrated_speed_scale"]!=1 or r["impact_height_fraction"]!=.84
           for r in (x,y)):
        return False
    ix,iy,iz=x["impulse_shelf_ns"]
    px,py,pz=x["contact_position_shelf_m"]
    middle=sum(p[0] for p in a["nominal_box_shelf_m"])
    expected=(-ix,iy,iz,middle-px,py,pz)
    actual=(*y["impulse_shelf_ns"],*y["contact_position_shelf_m"])
    return (ix>0 and math.isclose(iy,.08*ix) and iz==0 and
            all(math.isclose(i,j,abs_tol=1e-8) for i,j in zip(expected,actual,strict=True)))


def compare_surveys(original,mirror):
    def read(root):
        trials=json.loads((root/"full_shelf_visual_readback.json").read_bytes())["trials"]
        rows={t["case"]:t for t in trials}
        slots={tuple(t["slot"]) for t in trials}
        if len(rows)!=len(trials) or slots!={(l,c,1) for l in range(2,5) for c in range(1,13)} or len(rows)!=36:
            raise ValueError("require all 36 unique cases and stations")
        return rows
    a,b=read(original),read(mirror)
    for sku,t in a.items():
        if not mirrored_pair(t,b[sku]):
            raise ValueError("unmatched survey: "+sku)
        def outcome(record,root):
            contacts=inspect_trial(record,root)
            below=below_deck(record,root/(sku+"_tip"))
            return contacts,("missing" if below is None else "below" if below else "not_below")
        yield sku,outcome(t,original),outcome(b[sku],mirror)


def report(root):
    final = root / "full_shelf_visual_readback.json"
    trials = (json.loads(final.read_bytes())["trials"] if final.exists() else
              [json.loads(p.read_bytes()) for p in sorted(root.glob("*_tip/visual_trial.json"))])
    rows = {t["case"]: inspect_trial(t, root) for t in trials}
    heights = {t["case"]: below_deck(t, root / (t["case"]+"_tip")) for t in trials}
    print("below_source_deck", sorted(k for k,v in heights.items() if v))
    print("missing_geometry", sorted(k for k,v in heights.items() if v is None))
    print("identity_unresolved", [t["case"] for t in trials
          if (t.get("active_view") or {}).get("status")=="front_identity_unresolved"])
    if len(rows) != len(trials):
        raise ValueError("duplicate case")
    slots = {tuple(t.get("slot") or ()) for t in trials}
    expected = {(layer, column, 1) for layer in range(2, 5) for column in range(1, 13)}
    covered = final.exists() and len(rows) == 36 and slots == expected
    print("all_slots" if covered else "partial", len(rows), Counter(rows.values()))
    for kind in sorted(set(rows.values())):
        print(kind, sorted(sku for sku, status in rows.items() if status == kind))


if __name__ == "__main__":
    report(Path("vision"))
