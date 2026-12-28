"""Replay cold acquisition and complete camera dropouts without a robot or truth input."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from audit_depth_grasp_frontlock import plan_xz, sha
from audit_depth_grasp_frontlock_cohort import read, write
from depth_grasp_frontlock import rays, world_slot
from depth_grasp_frontlock_admission import SlotEnvelope
from depth_grasp_guarded_frontlock import GuardedFrontLock
from depth_grasp_normal_frontlock import NormalFrontLock


def first_image(path):
    with np.load(path, allow_pickle=False) as data:
        stamps = data["stamp_s"][:2]
        if stamps.shape != (2,) or not np.allclose(np.diff(stamps), .05, atol=1e-5):
            raise ValueError("Expected a synchronized shot at 20 Hz")
        depth = [data[s+"_depth_raw_mm"][0] for s in ("head","wrist")]
        ray = [rays(d.shape, data[s+"_intrinsic_cv"][0]) for d,s in zip(depth,("head","wrist"))]
        pose = [data[s+"_cam2world_gl"][0] for s in ("head","wrist")]
    return depth, ray, pose


def run(folder, old, out):
    manifest = folder/"training_manifest.json"
    scene = folder/"manifest.json"
    capture = folder/"capture_protocol.json"
    graph = old/"planogram.json"
    train = read(manifest)
    if (sha(manifest)!="6ad4ccd6c3fc02dce6d796dae836abe729a89bdfbf82aebcc06d07dec839edd6"
            or sha(graph)!="e51427ca154e596ddc3d5a3515dfb9db10a7a1a72ee049ba5e40dfe5132fa7be"
            or sha(capture)!=train["capture_protocol_sha256"]
            or sha(scene)!=read(capture)["source_scene_sha256"]):
        raise ValueError("Recording or calibration changed")
    catalog = {p["sku"]:p for level in read(scene)["per_level_catalog"].values() for p in level}
    graph_rows = read(graph)["graph"]
    receipts = []
    for r in train["examples"]:
        job = r["job"]
        sku, row = job["sku"], job["row"]
        paths = [p for root in (folder,old) if (p:=root/Path(r["file"]).name).is_file()]
        if job["split"]!="train" or len(paths)!=1 or sha(paths[0])!=r["sha256"]:
            raise ValueError("Wrong first image")
        d, k, p = first_image(paths[0])
        donor = "level_2_column_03.json" if sku=="PearCiderBottle" else "level_4_column_06.json"
        cal = read(old/"geometry"/donor)
        slot = world_slot(cal["rows"][0]["initial_fingerprint"]["slot"],
                          plan_xz(graph_rows,cal["sku"]),plan_xz(graph_rows,sku))
        spec = catalog[sku]
        envelope = SlotEnvelope(spec["diameter_m"],spec["first_row_setback_m"])
        height = spec["height_m"]
        legacy = NormalFrontLock(envelope.diameter_m,height).observe(d,k,p,slot)[0]
        attempt = GuardedFrontLock(envelope,height,row-1)
        result = attempt.observe(d,k,p,slot)[0]
        missing = [attempt.observe([np.zeros_like(x) for x in d],k,p,slot)[0] for _ in range(3)]
        recovered = attempt.observe(d,k,p,slot)[0]
        unknown = GuardedFrontLock(envelope,height,None).observe(d,k,p,slot)[0]
        stale = GuardedFrontLock(envelope,height,row-2).observe(d,k,p,slot)[0] if row>1 else None
        receipts.append(dict(sku=sku,row=row,source_sha256=r["sha256"],donor_sha256=sha(old/"geometry"/donor),
                             legacy=legacy,correct_inventory=result,unknown=unknown,stale=stale,
                             dropout_status=missing,after_dropout=recovered))
    if len(receipts)!=39 or len({(r["sku"],r["row"]) for r in receipts})!=39:
        raise ValueError("Incomplete development cohort")
    totals = {key:dict(Counter(r[key] for r in receipts if r[key] is not None))
              for key in ("legacy","correct_inventory","unknown","stale","after_dropout")}
    code = Path(__file__).parent
    write(out,dict(protocol="recorded_start_inventory_and_blank_camera_challenge_v1",commands_sent=0,
                   semantics="Recorded rows after expert retirement mimic stale ledger inputs; dropouts zero both depth frames. No GT fed to the tracker.",
                   source_sha256=sha(manifest),code_sha256={n:sha(code/n) for n in (
                       Path(__file__).name,"depth_grasp_guarded_frontlock.py","depth_grasp_normal_frontlock.py",
                       "depth_grasp_frontlock_admission.py")},totals=totals,rows=receipts))
    print(totals)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","old","out"):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
