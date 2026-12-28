"""Audit the accepted first-row corrective recording without training or executing."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from audit_depth_grasp_frontlock import plan_xz, score, sha
from audit_depth_grasp_frontlock_cohort import continuous_lock_violation, read, six_true_at_image, write
from audit_depth_grasp_normal_frontlock import estimate
from audit_depth_grasp_normal_masks import draw, metrics
from audit_depth_grasp_preclose_labels import close_samples
from depth_grasp_corrective_view import verify_brake_prefix
from depth_grasp_frontlock import world_slot
from depth_grasp_frontlock_admission import SlotEnvelope
from depth_grasp_frontlock_handoff import observe_pick
from depth_grasp_frontlock_mask import overlap_metrics


def run(record,cohort,old,out):
    declared=json.load(sys.stdin)
    for rel,receipt in declared.items():
        f=record/Path(rel).name
        if f.stat().st_size!=receipt["bytes"] or sha(f)!=receipt["sha256"]:
            raise ValueError("First pilot archive changed")
    pilot=read(record/"pilot_scope.json")
    done=read(record/"finished.json")
    accepted=read(record/"acceptance.json")
    prepared=accepted["replayed_first_handoff"]
    source=record/prepared["file"]
    if (not pilot["only_one_window"] or not pilot["no_training"]
            or (pilot["sku"],pilot["level"],pilot["column"],pilot["prefix_steps"])!=("PepsiPETProxy",2,3,138)
            or done["attempted"]!=1 or done["verified"]!=1 or done["promoted"] or not done["no_fit_started"]
            or not accepted["accepted"] or accepted["actor"]!=pilot["actor"] or sha(source)!=prepared["sha256"]):
        raise ValueError("Unexpected single-window evidence")
    sku=pilot["sku"]
    donor=old/"geometry/level_4_column_06.json"
    ref=read(donor)
    graph_file=old/"planogram.json"
    scene=cohort/"manifest.json"
    if (sha(graph_file)!="e51427ca154e596ddc3d5a3515dfb9db10a7a1a72ee049ba5e40dfe5132fa7be"
            or sha(scene)!=read(cohort/"capture_protocol.json")["source_scene_sha256"]):
        raise ValueError("Wrong frozen calibration or catalogue")
    graph=read(graph_file)["graph"]
    slot=world_slot(ref["rows"][0]["initial_fingerprint"]["slot"],plan_xz(graph,ref["sku"]),plan_xz(graph,sku))
    spec=next(r for g in read(scene)["per_level_catalog"].values() for r in g if r["sku"]==sku)
    envelope=SlotEnvelope(spec["diameter_m"],spec["first_row_setback_m"])
    out.mkdir()

    track=estimate(source,slot,spec["diameter_m"],spec["height_m"])
    masks=draw(source,track,slot,spec)
    track_file=out/"blind_track.json.gz"
    mask_file=out/"blind_masks.npz"
    with track_file.open("xb") as f:
        f.write(gzip.compress(json.dumps(track,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    with mask_file.open("xb") as f:
        np.savez_compressed(f,**masks)
    seal=out/"blind_manifest.json"
    write(seal,dict(source_sha256=sha(source),detector_sha256=sha(
                        Path(__file__).with_name("depth_grasp_normal_frontlock.py")),
                    donor_sha256=sha(donor),track_sha256=sha(track_file),mask_sha256=sha(mask_file),
                    used_truth=False,commands_sent=0))

    # The acceptance trace is allowed here as independent scoring and synchronization evidence.
    trace=read(record/"lane_row_1_trace.json")
    original=old/"learned/level_2_column_03_row_1_trace.json"
    old_report=read(old/"first_close_pairs.json")
    lineage=next(r for r in old_report["rows"] if r["sku"]==sku)
    n=pilot["prefix_steps"]
    if (sha(original)!=lineage["trace_sha256"][1] or lineage["window_step"]!=n
            or accepted["replay"]["verified_recovery_transition_steps"]!=n):
        raise ValueError("Incorrect original policy witness")
    brake=prepared["prefix_frames"]
    p=accepted["replay"]["verified_recovery_handoff"]
    if brake!=p["brake_ticks"]+p["settle_ticks"] or len(track)!=prepared["frames"]:
        raise ValueError("Wrong joined-frame count")
    steps=[dict(t,step=i+1) for i,t in enumerate(trace["preparation"][n:]+trace["steps"])]
    with np.load(source,allow_pickle=False) as raw:
        verify_brake_prefix(raw,brake,trace["preparation"],read(original)["steps"][:n])
        onset=close_samples(raw,steps)
        wrist=(raw["wrist_cam2world_gl"][:,:3,3]-slot[:3,3])@slot[:3,:3]
        visual=observe_pick([(h if s=="observed" else None,[len(x) for x in px]) for s,h,px in track],
                            wrist[:,:2],raw["state"][:,7],envelope,0)
        mask_stats={s:metrics(overlap_metrics(masks[s],raw[s+"_mask"])) for s in ("head","wrist")}
    tr=[(s,h,[np.asarray(x,int) for x in px]) for s,h,px in track]
    scores=score(source,tr)
    violation=continuous_lock_violation(tr,steps,envelope,0)
    before_exit=sum(w and not six_true_at_image(steps,i) for i,w in enumerate(visual["witness"]))
    report=dict(protocol="fc138_real_corrective_observation_blind_audit_v1",commands_sent=0,
                source_hashes=declared,blind_manifest_sha256=sha(seal),driver_sha256=sha(Path(__file__)),
                dit=dict(c6_prefix_matches=True,brake_frames_checked=brake,close=onset,
                         admitted_into_training=False),
                visual=dict(counts=Counter(f["label"] for f in scores["frames"]),mask_stats=mask_stats,
                            lock_violation=violation,admission=visual["admission"],
                            terminal_visual_exit=visual["terminal_witness"],witness_before_independent_exit=before_exit,
                            independent_terminal_exit=six_true_at_image(steps,len(steps)-1)))
    write(out/"audit.json",report)
    print(dict(close_frame=onset["first_close_frame"],visual=report["visual"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("record","cohort","old","out"):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
