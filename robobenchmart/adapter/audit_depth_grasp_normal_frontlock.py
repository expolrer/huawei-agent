"""Freeze all normal-based identity estimates before scoring. No masks in the predictor."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from audit_depth_grasp_cross_view import read,write
from audit_depth_grasp_frontlock import plan_xz,sha,score
from depth_grasp_frontlock import world_slot,rays
from depth_grasp_normal_frontlock import NormalFrontLock


def estimate(source,slot,diam,height):
    with np.load(source,allow_pickle=False) as s:
        d=[s[k+"_depth_raw_mm"] for k in ("head","wrist")]
        ps=[s[k+"_cam2world_gl"] for k in ("head","wrist")]
        ks=[s[k+"_intrinsic_cv"] for k in ("head","wrist")]
        stamps=s["stamp_s"]
    if (not len(stamps) or not np.allclose(np.diff(stamps),.05,atol=1e-5)
            or any(len(a)!=len(stamps) for a in d+ps+ks)
            or any(not np.allclose(k,k[0]) for k in ks)
            or any(not np.isfinite(p).all() for p in ps)):
        raise ValueError("Need synchronized calibrated observations")
    ray=[rays(x.shape[1:],k[0]) for x,k in zip(d,ks)]
    tracker=NormalFrontLock(diam,height)
    result=[]
    for i in range(len(stamps)):
        st,c,px=tracker.observe([x[i] for x in d],ray,[p[i] for p in ps],slot)
        result.append((st,c,[x.tolist() for x in px]))
    return result


def audit(folder,old,out):
    from hashlib import sha256
    import gzip,json
    train=folder/"training_manifest.json"
    if sha(train)!="6ad4ccd6c3fc02dce6d796dae836abe729a89bdfbf82aebcc06d07dec839edd6":
        raise ValueError("Different training cohort")
    val=folder/"heldout9_frozen/blind_manifest.json"
    graphfile=old/"planogram.json"
    if sha(graphfile)!="e51427ca154e596ddc3d5a3515dfb9db10a7a1a72ee049ba5e40dfe5132fa7be" or sha(folder/"manifest.json")!=read(folder/"capture_protocol.json")["source_scene_sha256"]:
        raise ValueError("Unverified calibration/catalogue")
    graph=read(graphfile)["graph"]
    cat={r["sku"]:r for group in read(folder/"manifest.json")["per_level_catalog"].values() for r in group}
    sources=[]
    for r in read(train)["examples"]:
        paths=[p for root in (folder,old) if (p:=root/Path(r["file"]).name).is_file()]
        if len(paths)!=1 or r["job"]["split"]!="train":
            raise ValueError("Ambiguous training record")
        sources.append(("train",paths[0],r["sha256"],r["job"]))
    for r in read(val)["records"]:
        sources.append(("regression9",folder/"unseen9_inputs"/r["file"],r["sha256"],r))
    if len(sources)!=48 or len({s[2] for s in sources})!=48:
        raise ValueError("Duplicate/missing recording")
    out.mkdir()
    sealed=[]
    for group,src,h,j in sources:
        if sha(src)!=h:
            raise ValueError("Recording hash changed")
        sku=j["sku"]
        name="level_2_column_03.json" if sku=="PearCiderBottle" else "level_4_column_06.json"
        donor=read(old/"geometry"/name)
        slot=world_slot(donor["rows"][0]["initial_fingerprint"]["slot"],plan_xz(graph,donor["sku"]),plan_xz(graph,sku))
        prediction=estimate(src,slot,cat[sku]["diameter_m"],cat[sku]["height_m"])
        dest=out/(group+"_"+src.stem+".json.gz")
        with dest.open("xb") as file:
            file.write(gzip.compress(json.dumps(prediction,separators=(",",":"),allow_nan=False).encode(),compresslevel=3,mtime=0))
        sealed.append(dict(group=group,sku=sku,row=j["row"],source=str(src),sha256=h,
                           predictions=dest.name,prediction_sha256=sha(dest)))
    seal=out/"blind_manifest.json"
    write(seal,dict(records=sealed,algorithm_sha256=sha(Path(__file__).with_name("depth_grasp_normal_frontlock.py")),
                    driver_sha256=sha(Path(__file__)),source_training_sha256=sha(train),original_validation_parent=sha(val),
                    algorithm="signed_surface_catalogue_radius_v1",used_truth=False,commands_sent=0))
    stats={}
    episodes=[]
    for x in sealed:
        path=out/x["predictions"]
        buf=path.read_bytes()
        if sha256(buf).hexdigest()!=x["prediction_sha256"] or sha(Path(x["source"]))!=x["sha256"]:
            raise ValueError("Input changed since blind pass")
        tr=[(s,c,[np.asarray(k,int) for k in px]) for s,c,px in json.loads(gzip.decompress(buf))]
        rep=score(Path(x["source"]),tr)
        episodes.append(dict(group=x["group"],sku=x["sku"],row=x["row"],**rep))
    for group in ("train","regression9"):
        subset=[e for e in episodes if e["group"]==group]
        frames=[v for e in subset for v in e["frames"]]
        stats[group]=dict(frames=len(frames),counts=dict(Counter(v["label"] for v in frames)),
            all_supported=sum(e["supported_all_frames"] for e in subset),
            phase_counts={k:dict(Counter(v["label"] for v in frames if v["phase"]==k)) for k in range(4)})
    write(out/"scores.json",dict(blind_manifest_sha256=sha(seal),episodes=episodes,stats=stats))
    print(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("folder","old","out"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    audit(a.folder,a.old,a.out)
