"""Cross-check a freely held can with direct RGB-D tracks and wrist transport."""

import argparse
import json
from pathlib import Path

import numpy as np

from closure_tracking import CAMERAS, match_pair
from grip_motion_audit import sha
from radial_pose import RadialProfile


def wrist_relative_evidence(source, dest, relative):
    """Measure how well the same colored surface moves with the wrist."""
    expected = source @ relative[:3, :3].T + relative[:3, 3]
    residual = np.linalg.norm(dest - expected, axis=1)
    if len(residual) < 16:
        return dict(status="attachment_support_insufficient", matches=len(residual))
    spread = np.linalg.svd(source - source.mean(0), compute_uv=False) / np.sqrt(len(source))
    p50, p90 = np.quantile(residual, [.5, .9])
    supported = spread[1] >= .002 and p50 <= .0015 and p90 <= .003
    return dict(status="attachment_depth_consistent" if supported else "attachment_depth_unresolved",
                matches=len(residual), median_residual_m=float(p50), p90_residual_m=float(p90),
                rms_feature_span_m=spread.tolist())


def pose_bank(out, world_from_slot, model, seed_track, free_observation, palette):
    prev = seed_track["cross_check"]
    final = free_observation["cross_check"]
    seed = np.asarray(seed_track["center_slot_m"]), np.asarray(seed_track["signed_axis_slot"])
    local = np.linalg.inv(world_from_slot)
    with np.load(out / "after_guide_unload_rgbd.npz", allow_pickle=False) as before, \
            np.load(out / "after_free_hold_rgbd.npz", allow_pickle=False) as after:
        relative = (local @ after["wrist_world_from_camera_cv"]
                    @ np.linalg.solve(before["wrist_world_from_camera_cv"], world_from_slot))
        rows = [match_pair(before, after, cam, local, model, *seed, palette, dense=True, subpixel=True)
                for cam in CAMERAS]
    wrist_before, wrist_after, _ = rows[CAMERAS.index("wrist")]
    attachment = wrist_relative_evidence(wrist_before, wrist_after, relative)
    attachment["cameras"] = {cam: row[2] for cam, row in zip(CAMERAS, rows)}
    options = []
    for match in final.get("direct_matches", []):
        if match["status"] == "pair_matched":
            options.append(dict(name=f"free_visual_anchor_{match['anchor_tick']}",
                                center_slot_m=match["center_slot_m"], signed_axis_slot=match["signed_axis_slot"]))
    if "final" in free_observation["incremental"]:
        chain = free_observation["incremental"]["final"]
        options.append(dict(name="free_visual_incremental", center_slot_m=chain["center_slot_m"],
                            signed_axis_slot=chain["signed_axis_slot"]))
    if attachment["status"] == "attachment_depth_consistent":
        for label, estimate in [("unload_consensus", seed_track), *[
                (f"unload_anchor_{r['anchor_tick']}", r) for r in prev["direct_matches"] if r["status"] == "pair_matched"]]:
            center = np.asarray(estimate["center_slot_m"])
            axis = np.asarray(estimate["signed_axis_slot"])
            options.append(dict(name="wrist_transport_" + label,
                                center_slot_m=(relative @ np.r_[center, 1.])[:3].tolist(),
                                signed_axis_slot=(relative[:3, :3] @ axis).tolist()))
    centers = np.array([x["center_slot_m"] for x in options])
    axes = np.array([x["signed_axis_slot"] for x in options])
    if options:
        center_span = float(np.linalg.norm(centers[:, None]-centers, axis=-1).max())
        axis_span = float(np.rad2deg(np.arccos(np.clip((axes @ axes.T).min(), -1., 1.))))
    else:
        center_span = axis_span = None
    return dict(status="pose_bank_for_collision_audit" if options else "free_pose_unresolved",
                attachment=attachment, retained_hypotheses=options, center_span_m=center_span,
                axis_span_deg=axis_span, motion_authorized=False)


def main():
    cli = argparse.ArgumentParser()
    for field in ("archive", "frame-report", "asset", "out"):
        cli.add_argument("--"+field, type=Path, required=True)
    args = cli.parse_args()
    archive = args.archive.resolve(strict=True)
    receipt = json.loads((archive / "disturbance_receipt.json").read_text())
    frame = json.loads(args.frame_report.read_text())
    source = "shared_closed_rgbd.npz"
    if receipt["case"] != "CherrySodaCan" or sha(archive / source) != sha(Path(frame["archive"]) / source):
        raise ValueError("free-hold archive and frame report do not share the closed-grasp calibration")
    u = receipt["shared_close_trial"]["separating_step"]["supported_pivot_preview"]["guide_unload"]
    p = u["turn_after_unload"]
    if not p["impulse_audit"]["guide_guard"]["free_hold_verified"] or not p["held_at_end"]:
        raise ValueError("archive lacks a verified detached hold")
    data = pose_bank(archive, np.asarray(frame["world_from_slot"]), RadialProfile.from_glb(args.asset),
                     p["observation"], p["free_righting_preview"]["observation"],
                     np.asarray(receipt["temporal_tip_track"]["final"]["color_signature"]))
    with args.out.open("x") as f:
        json.dump(dict(data, archive=str(archive)), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
