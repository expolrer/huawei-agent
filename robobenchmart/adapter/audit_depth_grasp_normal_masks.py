"""Compare normal-based silhouette seeds using the existing fixed mask construction."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from audit_depth_grasp_frontlock import plan_xz, sha
from audit_depth_grasp_frontlock_cohort import read, read_prediction, write
from depth_grasp_cross_view import projection
from depth_grasp_frontlock import rays, world_slot
from depth_grasp_frontlock_mask import overlap_metrics, visible_mask


SIDES = ("head", "wrist")


def draw(source, track, slot, spec):
    with np.load(source, allow_pickle=False) as data:
        depth = [data[s+"_depth_raw_mm"] for s in SIDES]
        pose = [data[s+"_cam2world_gl"] for s in SIDES]
        intr = [data[s+"_intrinsic_cv"] for s in SIDES]
        stamps = data["stamp_s"]
    if (len(track)!=len(stamps) or not len(stamps)
            or not np.allclose(np.diff(stamps),.05,atol=1e-5)
            or any(len(v)!=len(track) or not np.isfinite(v).all() for v in pose+intr)
            or any(len(v)!=len(track) for v in depth)
            or any(not np.allclose(k,k[:1]) for k in intr)):
        raise ValueError("Prediction and camera frames are not aligned")
    ray = [rays(d.shape[1:],k[0]) for d,k in zip(depth,intr)]
    masks = []
    for s in range(len(SIDES)):
        masks.append(np.stack([
            visible_mask(depth[s][i],ray[s],pose[s][i],slot,
                         h if state=="observed" else None,p[s],spec["diameter_m"],spec["height_m"])
            for i,(state,h,p) in enumerate(track)
        ]))
    head,wrist = masks
    repaired = head.copy()
    for i in np.flatnonzero(~head.any(axis=(1,2)) & wrist.any(axis=(1,2))):
        repaired[i] = projection(depth[1][i],wrist[i],ray[1],depth[0][i],intr[0][i],pose[1][i],pose[0][i])
    return dict(head=repaired,head_unrepaired=head,wrist=wrist)


def metrics(frames):
    visible = [f for f in frames if f["visible"]]
    if not visible:
        raise ValueError("No visible target to score")
    return dict(visible=len(visible),mean_iou=float(np.mean([f["iou"] for f in visible])),
                empty_on_visible=sum(not f["predicted"] for f in visible),
                nonempty_disjoint=sum(f["predicted"]>0 and f["intersection"]==0 for f in visible),
                below_half=sum(f["iou"]<.5 for f in visible),
                predicted_when_invisible=sum(f["predicted"]>0 and not f["visible"] for f in frames))


def run(folder,old,frozen,out):
    seal = frozen/"blind_manifest.json"
    parent = read(seal)
    plan = old/"planogram.json"
    train = folder/"training_manifest.json"
    val = folder/"heldout9_frozen/blind_manifest.json"
    scene = folder/"manifest.json"
    cap = folder/"capture_protocol.json"
    code = Path(__file__).parent
    if (parent["used_truth"] is not False or parent["commands_sent"]!=0
            or parent["algorithm"]!="signed_surface_catalogue_radius_v1"
            or parent["algorithm_sha256"]!=sha(code/"depth_grasp_normal_frontlock.py")
            or parent["source_training_sha256"]!=sha(train) or parent["original_validation_parent"]!=sha(val)
            or sha(cap)!=read(train)["capture_protocol_sha256"] or sha(scene)!=read(cap)["source_scene_sha256"]
            or sha(plan)!="e51427ca154e596ddc3d5a3515dfb9db10a7a1a72ee049ba5e40dfe5132fa7be"):
        raise ValueError("Frozen method, roster or calibration changed")
    refs = {
        "train": {r["sha256"]:r["job"] for r in read(train)["examples"]},
        "regression9": {r["sha256"]:r for r in read(val)["records"]},
    }
    groups = Counter(r["group"] for r in parent["records"])
    if groups!={"train":39,"regression9":9} or len({r["sha256"] for r in parent["records"]})!=48:
        raise ValueError("Incomplete or duplicated prediction roster")

    out.mkdir()
    for group in refs:
        (out/group).mkdir()
    catalog = {r["sku"]:r for level in read(scene)["per_level_catalog"].values() for r in level}
    graph = read(plan)["graph"]
    items = []
    for r in parent["records"]:
        group = r["group"]
        sku = r["sku"]
        j = refs[group][r["sha256"]]
        src = Path(r["source"]).resolve()
        permitted = (folder.resolve(),old.resolve()) if group=="train" else ((folder/"unseen9_inputs").resolve(),)
        if src.parent not in permitted or sha(src)!=r["sha256"]:
            raise ValueError("Unexpected recording")
        track = read_prediction(frozen,r,src,j)
        donor = old/"geometry"/("level_2_column_03.json" if sku=="PearCiderBottle" else "level_4_column_06.json")
        cal = read(donor)
        slot = world_slot(cal["rows"][0]["initial_fingerprint"]["slot"],
                          plan_xz(graph,cal["sku"]),plan_xz(graph,sku))
        masks = draw(src,track,slot,catalog[sku])
        dest = out/group/(src.stem+"_normal_masks.npz")
        with dest.open("xb") as stream:
            np.savez_compressed(stream,**masks)
        items.append((group,src,dict(sku=sku,row=r["row"],episode=src.name,source_sha256=r["sha256"],
                                    predicted=dest.name,prediction_sha256=sha(dest),calibration_sha256=sha(donor))))

    manifests = {}
    for group in refs:
        manifest = out/group/"blind_manifest.json"
        write(manifest,dict(protocol="signed_surface_seeds_with_fixed_measured_projection_v1",
              used_truth=False,commands_sent=0,track_manifest_sha256=sha(seal),
              code_sha256={f:sha(code/f) for f in (Path(__file__).name,"depth_grasp_frontlock_mask.py","depth_grasp_cross_view.py")},
              records=[r for g,_,r in items if g==group]))
        manifests[group] = sha(manifest)
    rows = []
    for group,src,r in items:
        dest = out/group/r["predicted"]
        if sha(src)!=r["source_sha256"] or sha(dest)!=r["prediction_sha256"]:
            raise ValueError("Artifact changed before scoring")
        with np.load(src,allow_pickle=False) as truth, np.load(dest,allow_pickle=False) as masks:
            for key in ("head_unrepaired","head","wrist"):
                tf = "wrist_mask" if key=="wrist" else "head_mask"
                frames = overlap_metrics(masks[key],truth[tf])
                for f,p in zip(frames,truth["phase"],strict=True):
                    f["phase"] = int(p)
                rows.append(dict(group=group,sku=r["sku"],row=r["row"],view=key,frames=frames))
    def selected(group,s):
        return [f for ep in rows if ep["view"]==s and ep["group"]==group for f in ep["frames"]]
    scores = {g:{s:metrics(selected(g,s)) for s in ("head_unrepaired","head","wrist")} for g in refs}
    write(out/"mask_scores.json",dict(blind_manifests=manifests,stats=scores,rows=rows))
    print(scores)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","old","frozen","out"):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
