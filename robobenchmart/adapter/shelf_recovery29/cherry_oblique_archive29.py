"""Compare oblique contact geometry without replaying the arm to stand-off."""

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from cherry_supported_workspace import observation_family
from cherry_visual_retarget29 import screen_visual_touch
from full_shelf_contact_bump96 import bump
from full_shelf_recovery_probe import checked, matrix
from full_shelf_visual_probe import IMPULSES, run
from payload_geometry import visual_matrix
from recovery import Rejected
from shared_exit import SharedExitCheck


CASE = "CherrySodaCan"
PROFILE = "cherry_pivot_threshold"
STANDOFF_RGBD = "cherry_dense_standoff_rgbd.npz"


def verify_static_views(current, archive):
    with np.load(current, allow_pickle=False) as now, np.load(archive, allow_pickle=False) as old:
        for view in ("head", "right_head", "wrist"):
            for key in (view + "_intrinsic_cv", view + "_world_from_camera_cv", view + "_depth_m"):
                if not np.array_equal(old[key], now[key]):
                    raise Rejected(f"current settled {key} differs from the calibrated archive")


def scan(hold, shelf, target, before, obs, nominal, search, model, out, *, archive, trial, prior,
         evidence, planner, center_disk, body_support, raised_palm, feedback, station_connector,
         station_receipt, receipt_digest, station_replay, short_probe, audit_probe, gap_extension, body_recenter,
         local_retarget, upward_retarget, collect_contact_view, clock_retarget):
    frame = matrix(shelf)
    inverse = np.linalg.inv(frame)
    if not np.allclose(inverse, trial["shelf_from_world"], rtol=0., atol=1e-7):
        raise Rejected("archived pose uses a different shelf frame")
    if not np.allclose(nominal, trial["nominal_box_shelf_m"], rtol=0., atol=1e-7):
        raise Rejected("archived pose uses a different nominal slot")
    settled = "disturbed_080.npz"
    verify_static_views(out / settled, archive / settled)
    initial = visual_matrix(trial["active_view"]["end_refined_pose"])
    height, radius = float(model.z[-1]), float(model.radius.max())
    family, _ = observation_family(initial, height, evidence)
    candidates = [c for c in prior["candidates"]
                  if c.get("dense_connector", {}).get("approach_hypotheses") == len(family) and c.get("approach_arm_rad")]
    if len(candidates) != 1 or prior["standoff_replay"]["status"] != "observation_completed":
        raise Rejected("archive has no unique physically replayed all-pose stand-off")
    checker = SharedExitCheck(hold.env, target, frame, planner)
    q = np.asarray(candidates[0]["approach_arm_rad"][-1], dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise Rejected("archive stand-off joint vector is invalid")
    # Change the planning model only. The simulator arm never follows this path.
    station_start = checker.start.copy()
    checker.start[checker.indices] = q
    checker.place(initial, checker.start)
    side = 1 if np.asarray(prior["outward"]) @ initial[:3, 2] > 0. else -1

    def progress(result):
        tmp = out / "oblique_archive.pending"
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(out / "oblique_archive_progress.json")

    if body_support:
        from cherry_body_support29 import screen_body_support

        if body_recenter is not None and not collect_contact_view:
            from cherry_calibrated_body29 import rescreen

            result = rescreen(checker, initial, family, model, station_receipt, body_recenter, station_start, progress,
                              retarget=local_retarget, upward_retarget=upward_retarget, clock_retarget=clock_retarget)
            return dict(status="calibrated_body_geometry_diagnostic", settled_depth_identical=True,
                        body_support=result, arm_commands=0, contact_commands=0)
        if station_replay is not None:
            from cherry_body_station_replay29 import replay_station

            result = replay_station(hold, shelf, checker, initial, family, model, station_receipt,
                                    receipt_digest, station_replay, station_start, out,
                                    probe_target=target if short_probe else None, audit_probe=audit_probe,
                                    gap_extension=gap_extension, view_refit=body_recenter if collect_contact_view else None)
            return dict(status="guarded_body_station_probe" if short_probe else "guarded_body_station_observation",
                        settled_depth_identical=True, body_station_replay=result,
                        arm_commands=(result["replay"]["arm_commands"] + result.get("probe", {}).get("probe_commands", 0)
                                      + result.get("additional_view", {}).get("arm_commands", 0)),
                        contact_commands=result["contact_commands"])
        if station_receipt is not None:
            from cherry_body_station_resume29 import resume_station

            result = resume_station(checker, initial, family, model, station_receipt, station_start,
                                    feedback, progress=progress, receipt_digest=receipt_digest)
        else:
            result = screen_body_support(checker, initial, family, model, progress=progress, raised_palm=raised_palm,
                                         feedback=feedback, station_start=station_start if station_connector else None)
        return dict(status="archived_body_support_diagnostic", settled_depth_identical=True,
                    archived_standoff_arm_rad=q.tolist(), arm_commands=0, contact_commands=0, body_support=result)
    result = screen_visual_touch(checker, initial, family, archive / STANDOFF_RGBD, inverse, height, radius, side,
                                 aisle_wrist=True, oblique=True, refined=not center_disk,
                                 centered=center_disk, progress=progress)
    return dict(status="archived_standoff_diagnostic", settled_depth_identical=True,
                archived_standoff_arm_rad=q.tolist(), arm_commands=0, contact_commands=0, visual_touch=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("root", "aligned-stations", "prior-report", "evidence", "out"):
        parser.add_argument("--" + item, type=Path, required=True)
    for item in ("prior-report-sha256", "capture-sha256", "evidence-sha256"):
        parser.add_argument("--" + item, required=True)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--center-disk", action="store_true")
    variant.add_argument("--body-support", action="store_true")
    variant.add_argument("--body-support-raised-palm", action="store_true")
    parser.add_argument("--raised-palm-feedback", type=Path)
    parser.add_argument("--raised-palm-feedback-sha256")
    parser.add_argument("--station-connector", action="store_true")
    parser.add_argument("--station-receipt", type=Path)
    parser.add_argument("--station-receipt-sha256")
    parser.add_argument("--station-replay-verification", type=Path)
    parser.add_argument("--station-replay-verification-sha256")
    parser.add_argument("--station-touch-observation", type=Path)
    parser.add_argument("--station-touch-observation-sha256")
    parser.add_argument("--station-touch-audit", action="store_true")
    parser.add_argument("--station-probe-gap", type=Path)
    parser.add_argument("--station-probe-gap-sha256")
    parser.add_argument("--recentered-body", type=Path)
    parser.add_argument("--recentered-body-sha256")
    parser.add_argument("--recenter-local-retarget", action="store_true")
    parser.add_argument("--recenter-upward-retarget", action="store_true")
    parser.add_argument("--recenter-clock-retarget", action="store_true")
    parser.add_argument("--collect-contact-view", action="store_true")
    args = parser.parse_args()
    if (bool(args.raised_palm_feedback) != bool(args.raised_palm_feedback_sha256) or
            (args.raised_palm_feedback and not args.body_support_raised_palm)):
        parser.error("stand-off feedback requires the raised-palm mode and a verified prior report")
    if args.station_connector and not args.raised_palm_feedback:
        parser.error("station connector requires a reviewed raised-palm correction")
    if (bool(args.station_receipt) != bool(args.station_receipt_sha256) or
            (args.station_receipt and not args.station_connector)):
        parser.error("station receipt requires the station connector and its receipt SHA256")
    if (bool(args.station_replay_verification) != bool(args.station_replay_verification_sha256) or
            (args.station_replay_verification and not args.station_receipt)):
        parser.error("station replay requires the original and complete verification receipts")
    if (bool(args.station_touch_observation) != bool(args.station_touch_observation_sha256)
            or (args.station_touch_observation and not args.station_replay_verification)):
        parser.error("a short touch requires a protected observation replay and its SHA256")
    if args.station_touch_audit and not args.station_touch_observation:
        parser.error("touch audit requires a reviewed short-touch replay")
    if (bool(args.station_probe_gap) != bool(args.station_probe_gap_sha256)
            or (args.station_probe_gap and not args.station_touch_audit)):
        parser.error("a gap probe requires the old physical geometry audit and an active probe audit")
    if (bool(args.recentered_body) != bool(args.recentered_body_sha256)
            or (args.recentered_body and not args.station_receipt)
            or (args.recentered_body and args.station_replay_verification and not args.collect_contact_view)):
        parser.error("new body geometry requires the original route receipt and an explicit view-only replay")
    if (args.collect_contact_view and (not args.recentered_body or not args.station_replay_verification
                                     or args.station_touch_observation)):
        parser.error("new contact view requires the validated replay and cannot be combined with a touch")
    if (args.recenter_local_retarget or args.recenter_upward_retarget or args.recenter_clock_retarget) and not args.recentered_body:
        parser.error("local retarget requires the independently confirmed new body center")
    root = args.root.resolve(strict=True)
    report_path = args.prior_report.resolve(strict=True)
    if not report_path.is_relative_to(root / "audits/recovery_v02"):
        parser.error("archived stand-off must come from the same project")
    report = json.loads(checked(report_path, args.prior_report_sha256))
    trial, = report["trials"]
    shelf = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    stations = args.aligned_stations.resolve(strict=True)
    fingerprint = sha256(stations.read_bytes()).hexdigest()
    if (report["published_shelf"] != str(shelf.resolve()) or report["aligned_stations_sha256"] != fingerprint
            or trial["case"] != CASE or trial["impulse"] != PROFILE or trial["slot"] != [2, 9, 1]):
        parser.error("archive shelf, station calibration, case or perturbation differs")
    prior = trial["active_view"]["axial_pusher_screen"]
    archive = report_path.parent / f"{CASE}_{PROFILE}"
    checked(archive / STANDOFF_RGBD, args.capture_sha256)
    evidence = json.loads(checked(args.evidence, args.evidence_sha256))
    station_receipt = None
    if args.station_receipt:
        receipt_path = args.station_receipt.resolve(strict=True)
        if not receipt_path.is_relative_to(root / "audits/recovery_v02"):
            parser.error("station receipt must come from the same project")
        station_receipt = json.loads(checked(receipt_path, args.station_receipt_sha256))
        verify_static_views(receipt_path.parent / "disturbed_080.npz", archive / "disturbed_080.npz")
    station_replay = None
    if args.station_replay_verification:
        replay_path = args.station_replay_verification.resolve(strict=True)
        if not replay_path.is_relative_to(root / "audits/recovery_v02"):
            parser.error("complete verification must come from the same project")
        verify = json.loads(checked(replay_path, args.station_replay_verification_sha256))
        entry, = verify["trials"]
        active = entry["active_view"]
        if (verify["published_shelf"] != report["published_shelf"] or verify["aligned_stations_sha256"] != fingerprint
                or entry["slot"] != trial["slot"] or entry["case"] != trial["case"]
                or entry["impulse"] != trial["impulse"] or not active.get("settled_depth_identical")
                or active["arm_commands"] != 0):
            parser.error("complete verification is not from the same settled scene")
        station_replay = active["body_support"]
    if args.station_touch_observation:
        previous = args.station_touch_observation.resolve(strict=True)
        if not previous.is_relative_to(root / "audits/recovery_v02"):
            parser.error("protected observation must come from the same project")
        data = json.loads(checked(previous, args.station_touch_observation_sha256))
        entry, = data["trials"]
        active = entry["active_view"]
        observed = active["body_station_replay"]
        if (data["published_shelf"] != report["published_shelf"] or data["aligned_stations_sha256"] != fingerprint
                or entry["slot"] != trial["slot"] or entry["case"] != trial["case"]
                or entry["impulse"] != trial["impulse"] or active["status"] != "guarded_body_station_observation"
                or not active.get("settled_depth_identical") or observed["status"] != "observation_completed"
                or observed["replay"]["contacts"] or observed["contact_commands"] != 0
                or observed["target_readback"]["status"] != "visible_body_consistent"):
            parser.error("preceding run does not prove a protected approach with fresh target depth")
    gap_extension = None
    if args.station_probe_gap:
        calibration = args.station_probe_gap.resolve(strict=True)
        if not calibration.is_relative_to(root / "audits/recovery_v02"):
            parser.error("physical geometry audit must come from the same project")
        data = json.loads(checked(calibration, args.station_probe_gap_sha256))
        entry, = data["trials"]
        active = entry["active_view"]
        if (data["published_shelf"] != report["published_shelf"] or data["aligned_stations_sha256"] != fingerprint
                or entry["slot"] != trial["slot"] or entry["case"] != trial["case"]
                or entry["impulse"] != trial["impulse"] or active["status"] != "guarded_body_station_probe"
                or not active.get("settled_depth_identical") or active["contact_commands"] != 0
                or active["body_station_replay"]["status"] != "observation_completed"):
            parser.error("gap audit is not from the same protected no-contact short probe")
        gap_extension = active["body_station_replay"]["probe"]
    body_recenter = None
    if args.recentered_body:
        refit_path = args.recentered_body.resolve(strict=True)
        if not refit_path.is_relative_to(root / "audits/recovery_v02"):
            parser.error("visual recenter must come from the same project")
        body_recenter = json.loads(checked(refit_path, args.recentered_body_sha256))
    feedback = None
    if args.raised_palm_feedback:
        data = json.loads(checked(args.raised_palm_feedback, args.raised_palm_feedback_sha256))
        entry, = data["trials"]
        active = entry["active_view"]
        feedback = active["body_support"]
        if (data["published_shelf"] != report["published_shelf"] or data["aligned_stations_sha256"] != fingerprint
                or entry["slot"] != trial["slot"] or entry["impulse"] != trial["impulse"]
                or entry["case"] != trial["case"] or not active.get("settled_depth_identical")
                or not feedback.get("raised_palm") or active["arm_commands"] != 0):
            parser.error("first-contact feedback is not from the same archived raised-palm diagnostic")
    IMPULSES[PROFILE] = 0., 0.
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        args.out.resolve(), "cuda:0", CASE, True, selected_impulse=PROFILE,
        scan=partial(scan, archive=archive, trial=trial, prior=prior, evidence=evidence,
                     planner=root / "recovery_full_shelf.Je35cnRJ/frozen_fixture/frame_consistent_planner.py",
                     center_disk=args.center_disk, body_support=args.body_support or args.body_support_raised_palm,
                     raised_palm=args.body_support_raised_palm, feedback=feedback,
                     station_connector=args.station_connector, station_receipt=station_receipt,
                     receipt_digest=args.station_receipt_sha256, station_replay=station_replay,
                     short_probe=bool(args.station_touch_observation), audit_probe=args.station_touch_audit,
                     gap_extension=gap_extension, body_recenter=body_recenter,
                     local_retarget=args.recenter_local_retarget, upward_retarget=args.recenter_upward_retarget,
                     collect_contact_view=args.collect_contact_view, clock_retarget=args.recenter_clock_retarget),
        published_shelf=shelf, aligned_stations=(stations, fingerprint),
        disturbance=partial(bump, speed_budget=None))


if __name__ == "__main__":
    main()
