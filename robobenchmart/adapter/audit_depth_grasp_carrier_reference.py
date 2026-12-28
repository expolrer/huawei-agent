"""Offline camera-origin vs encoder TCP co-motion test; never selects per-object winners."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from audit_depth_grasp_frontlock import plan_xz, sha
from audit_depth_grasp_frontlock_cohort import read, read_prediction, sealed_predictions, six_true_at_image, write
from depth_grasp_frontlock import world_slot
from depth_grasp_frontlock_admission import SlotEnvelope
from depth_grasp_frontlock_handoff import observe_pick
from score_depth_grasp_frontlock_stock import verify_steps


def audit(folder,old,pred_dir,out):
    manifest=folder/"training_manifest.json"
    plan=old/"planogram.json"
    scene=folder/"manifest.json"
    cap=folder/"capture_protocol.json"
    seal,pred=sealed_predictions(pred_dir)
    training=read(manifest)
    if (sha(manifest)!=read(seal)["source_training_sha256"]
            or sha(plan)!="e51427ca154e596ddc3d5a3515dfb9db10a7a1a72ee049ba5e40dfe5132fa7be"
            or sha(cap)!=training["capture_protocol_sha256"] or sha(scene)!=read(cap)["source_scene_sha256"]
            or set(pred)!={r["sha256"] for r in training["examples"]}):
        raise ValueError("Test must retain the archived development roster and calibration")
    catalogue={r["sku"]:r for group in read(scene)["per_level_catalog"].values() for r in group}
    graph=read(plan)["graph"]
    rows=[]
    for record in training["examples"]:
        job=record["job"]
        sku,row=job["sku"],job["row"]
        rec=pred[record["sha256"]]
        source=Path(rec["source"]).resolve(strict=True)
        if (job["split"]!="train" or source.parent not in (folder.resolve(),old.resolve())
                or sha(source)!=record["sha256"]):
            raise ValueError("Unexpected development recording")
        fit=read_prediction(pred_dir,rec,source,job)
        trace=folder/f"level_{job['level']}_column_{job['column']:02d}_row_{row}_trace.json"
        lane=read(folder/f"level_{job['level']}_column_{job['column']:02d}.json")
        pick=lane["rows"][row-1]
        if (lane["sku"]!=sku or pick["actor"]!=job["actor"]
                or pick["recording"]["sha256"]!=record["sha256"] or not pick["held_clear"]):
            raise ValueError("Recording does not match the archived expert pick")
        steps=read(trace)["steps"]
        donor=read(old/"geometry"/("level_2_column_03.json" if sku=="PearCiderBottle" else "level_4_column_06.json"))
        slot=world_slot(donor["rows"][0]["initial_fingerprint"]["slot"],plan_xz(graph,donor["sku"]),plan_xz(graph,sku))
        spec=catalogue[sku]
        envelope=SlotEnvelope(spec["diameter_m"],spec["first_row_setback_m"])

        def to_plane(x):
            return ((x-slot[:3,3])@slot[:3,:3])[:,:2]

        with np.load(source,allow_pickle=False) as data:
            verify_steps(data,steps)
            opening=data["state"][:,7]
            wrist=to_plane(data["wrist_cam2world_gl"][:,:3,3])
        if len(fit)!=len(steps):
            raise ValueError("Camera and trace do not span the same frames")
        # The trace stores post-command TCP. Image zero has no such measurement.
        tool=np.vstack((np.zeros(2),to_plane(np.asarray([e["measured_tcp_xyz"] for e in steps[:-1]]))))
        sensor=[(hyp if state=="observed" else None,[len(p) for p in pixels]) for state,hyp,pixels in fit]
        no_first_motion=[(sensor[0][0],(0,0)),*sensor[1:]]
        modes=dict(wrist=observe_pick(sensor,wrist,opening,envelope,row-1),
                   tcp=observe_pick(no_first_motion,tool,opening,envelope,row-1))
        report={}
        for name,result in modes.items():
            report[name]=dict(terminal=result["terminal_witness"],first_frame=result["first_witness_frame"],
                before_independent_exit_frames=sum(v and not six_true_at_image(steps,i)
                                                  for i,v in enumerate(result["witness"])))
        rows.append(dict(sku=sku,row=row,episode_sha256=record["sha256"],trace_sha256=sha(trace),
                         reference_reports=report))
    if len(rows)!=39 or len({(r["sku"],r["row"]) for r in rows})!=39:
        raise ValueError("Incomplete replay")
    counts=Counter(
        ("pass" if r["reference_reports"]["wrist"]["terminal"] else "fail")+" wrist / "+
        ("pass" if r["reference_reports"]["tcp"]["terminal"] else "fail")+" tcp" for r in rows)
    premature={s:sum(r["reference_reports"][s]["before_independent_exit_frames"] for r in rows)
               for s in ("wrist","tcp")}
    write(out,dict(protocol="frozen_carry_motion_reference_ablation_v1",commands_sent=0,
                   scope="39 expert-positive segments; independent motion checks, not live holding or retirement",
                   prediction_manifest_sha256=sha(seal),driver_sha256=sha(Path(__file__)),
                   count_by_agreement=counts,witness_before_independent_exit_frames=premature,rows=rows))
    print(dict(counts),premature)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","old","pred_dir","out"):
        parser.add_argument(name,type=Path)
    audit(**vars(parser.parse_args()))
