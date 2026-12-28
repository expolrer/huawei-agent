"""Normalize existing recovery receipts without inventing executed stages."""

import argparse
import hashlib
import json
from pathlib import Path


STAGES = ("trigger", "observe", "select_grasp", "close", "held", "carry", "right_and_place",
          "settled_after_release_and_withdraw", "downstream")


def status(name, result="not_run", *, frames=None, detail=None):
    return dict(stage=name, result=result, reached=result != "not_run", frames=frames, detail=detail)


def frames(run):
    first = run.get("initial_hold", {}).get("physics_steps")
    last = run.get("final_hold", {}).get("physics_steps")
    return [first, last] if first is not None and last is not None else None


def normalize(path):
    raw = path.read_bytes()
    row = json.loads(raw)
    stages = {name: status(name) for name in STAGES}
    timeline = row.get("phase_frames", {})
    stages["trigger"] = status("trigger", "done", frames=timeline.get("trigger"), detail=row["impulse"])
    visual = row.get("perception") or {}
    if visual:
        stages["observe"] = status("observe", "done", frames=timeline.get("observe"), detail=visual.get("status"))
    shared = row.get("shared_exit_preview") or {}
    approach = shared.get("approach") or row.get("pregrasp_check") or {}
    attempts = approach.get("attempts", [])
    admission = approach.get("predicted_extraction") or {}
    chosen = approach.get("chosen")
    place = row.get("executed_placement") or {}
    first_failure = None
    candidates = []
    for ix, a in enumerate(attempts, 1):
        tested = a.get("predicted_extraction") or {}
        key = tested.get("status", a.get("reason"))
        waypoint = a.get("waypoint", {})
        observed = [x["predicted_visibility"]["status"] for x in tested.get("checks", [])
                    if x.get("predicted_visibility")]
        candidates.append(dict(candidate=ix, pose_slot=waypoint.get("grasp_xyz"),
                               basis_slot=waypoint.get("basis"), result=key,
                               view_gate_passed=len(observed) == 2 and all(
                                   view == "predicted_view_support" for view in observed)))
    if approach:
        passed = approach["status"] == "pregrasp_validated_without_execution"
        stages["select_grasp"] = status("select_grasp", "passed" if passed else "failed",
                                        frames=timeline.get("select_grasp"),
                                        detail=shared.get("status", approach.get("detail")))
        if not passed:
            shortlist = [c["candidate"] for c in candidates
                         if c["view_gate_passed"] and c["result"] == "shared_egress_rejected"]
            first_failure = dict(stage="select_grasp",
                                 reason="no shared carry path for the view-qualified candidate" if shortlist
                                 else stages["select_grasp"]["detail"], view_qualified_candidates=shortlist)
    grasp = row.get("shared_close_trial") or row.get("executed_grasp") or {}
    close = grasp.get("closure") or {}
    hold_samples = close.get("grasp_sensor", [])
    consecutive = 0
    for sample in reversed(hold_samples):
        if not sample:
            break
        consecutive += 1
    if close:
        ok = close.get("status") == "motion_reached"
        stages["close"] = status("close", "passed" if ok else "failed", frames=frames(close),
                                  detail=close.get("detail"))
        held = grasp.get("status") == "grasp_confirmed_without_lift"
        close_frames = frames(close)
        confirmed_window = [close_frames[1] - consecutive + 1, close_frames[1]] if close_frames and consecutive else None
        stages["held"] = status("held", "passed" if held else "failed", frames=confirmed_window,
                                 detail=dict(trailing_confirmed_samples=consecutive,
                                             target_motion_m=close.get("target_origin_motion_m")))
        if not ok or not held:
            first_failure = first_failure or dict(stage="close" if not ok else "held", reason=grasp.get("status"))
    elif grasp and grasp.get("status") not in (None, "closure_not_admitted"):
        first_failure = first_failure or dict(stage="select_grasp", reason=grasp.get("status"))
    refit = grasp.get("held_rgbd_refit") or {}
    if refit and refit.get("status") != "two_pose_refit":
        first_failure = first_failure or dict(stage="carry_admission", reason=refit.get("reason", refit["status"]))
    carry = row.get("executed_extraction") or {}
    if carry.get("reports"):
        good = carry.get("status") == "extracted_while_held"
        stages["carry"] = status("carry", "passed" if good else "failed", detail=carry.get("status"))
        if not good:
            first_failure = first_failure or dict(stage="carry", reason=carry.get("status"))
    if place.get("placed"):
        stages["right_and_place"] = status("right_and_place", "passed", detail=place)
    if place.get("release_and_withdraw_verified"):
        stages["settled_after_release_and_withdraw"] = status(
            "settled_after_release_and_withdraw", "passed" if place.get("settled") else "failed", detail=place)
    station = row["station"]
    motion_video = row.get("recovery_video") or {}
    return dict(source=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                group="geometry_development", object=row["case"],
                initial_state=dict(trace_sha256=station["trace_sha256"], arm_rad=station["arm_reference_rad"],
                                   torso_m=station["lift_reference_m"], impulse=row["impulse"],
                                   target_origin_before_slot_m=row.get("independent_simulation_audit", {}).get(
                                       "before_origin_slot_m")),
                scene_sources=row.get("source_hashes"), fixture=row.get("fixtures"),
                frames_note="Missing frame intervals were not recorded in the original receipt.",
                stages=list(stages.values()), chosen_pose=chosen, candidates=candidates,
                dry_egress_admitted=admission.get("status") == "extraction_path_validated",
                first_failure=first_failure, grasped_rgbd_refit=refit,
                video=dict(baseline=None, recovery=motion_video.get("path"), frame_index=motion_video.get("frame_index"),
                           frames=motion_video.get("frames"), fps=motion_video.get("fps"),
                           status="recovery_recorded_baseline_pending" if motion_video.get("path") else
                           "continuous_video_not_recorded_for_this_run"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    runs = [normalize(path.resolve(strict=True)) for path in args.receipts]
    metrics = {}
    for stage in STAGES:
        values = [s["result"] for r in runs for s in r["stages"] if s["stage"] == stage]
        metrics[stage] = dict(successes=values.count("passed"), evaluated=sum(x in ("passed", "failed") for x in values),
                              not_run=values.count("not_run"))
    report = dict(schema="recovery_stage_v2", runs=runs, development_stage_counts=metrics,
                  acceptance=dict(recovery="upright and independently stable after release and withdrawal of the hand",
                                  requires_recovery_full_shelf_exit=False,
                                  downstream="unchanged front-stop visual_pick on fresh camera frames",
                                  passes_pose_or_grasp_from_recovery=False,
                                  historical_terminal_hold_steps=6, historical_terminal_clearance_m=.017,
                                  historical_terminal_requires_no_target_neighbor_contact=True))
    with args.out.open("x", encoding="utf-8") as dest:
        json.dump(report, dest, indent=2)
        dest.write("\n")


if __name__ == "__main__":
    main()
