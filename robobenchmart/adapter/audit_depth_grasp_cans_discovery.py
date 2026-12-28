"""Time the existing visual grasp-band gate along three sealed expert approaches."""
import argparse
from pathlib import Path

import numpy as np

from audit_depth_grasp_frontlock import plan_xz, sha
from audit_depth_grasp_frontlock_cohort import read, read_prediction, sealed_predictions, write
from depth_grasp_frontlock import rays, world_slot
from depth_grasp_frontlock_admission import SlotEnvelope
from depth_grasp_visual_pregrasp import measured_pixels_in_slot, pregrasp_candidate
from score_depth_grasp_frontlock_stock import verify_steps


SKUS = ("TonicWaterCan", "GingerAleCan", "CherrySodaCan")
CAMERAS = ("head", "wrist")


def first_run(frames, count):
    """Return the frame that would confirm the run, not its backdated start."""
    streak = 0
    for i, accepted in enumerate(frames):
        streak = streak + 1 if accepted else 0
        if streak == count:
            return i
    return None


def support(raw, masks, track, slot, spec, end):
    envelope = SlotEnvelope(spec["diameter_m"], spec["first_row_setback_m"])
    series = {}
    for side in CAMERAS:
        dep = raw[side + "_depth_raw_mm"]
        intr = raw[side + "_intrinsic_cv"]
        cam = raw[side + "_cam2world_gl"]
        ms = masks[side]
        if (dep.shape != ms.shape or len(dep) != len(intr) or len(dep) != len(cam)
                or len(dep) != len(track) or not np.isin(ms[:end + 1], [0, 1]).all()):
            raise ValueError("Visual mask, raw depth and transform are not synchronized")
        series[side] = dep, intr, cam, ms
    for i in range(end + 1):
        status, fit, _ = track[i]
        points = []
        for dep, intr, cam, ms in series.values():
            d = dep[i]
            points.append(measured_pixels_in_slot(d, rays(d.shape, intr[i]),
                          np.flatnonzero(ms[i]), cam[i], slot))
        yield pregrasp_candidate(envelope, spec["height_m"],
                                 fit if status == "observed" else None, points, slot, 0)


def summarize(raw, steps, series):
    close = len(series) - 1
    poses = raw["wrist_cam2world_gl"][:close + 1, :3, 3]
    travel = np.r_[0., np.cumsum(np.linalg.norm(np.diff(poses, axis=0), axis=1))]

    def describe(i):
        if i is None:
            return None
        # Raw image i is pre-action i; trace step i is feedback from the previous action.
        tcp = np.asarray(steps[i - 1]["measured_tcp_xyz"]) if i else None
        proposal = series[i].get("insertion_world_m")
        return dict(frame=i, ms_before_first_close=50 * (close - i),
                    wrist_camera_net_mm=float(np.linalg.norm(poses[i] - poses[0]) * 1000),
                    wrist_camera_path_mm=float(travel[i] * 1000),
                    tcp_to_proposed_insert_mm=float(np.linalg.norm(tcp - proposal) * 1000)
                    if proposal is not None and tcp is not None else None)

    admitted = [p["status"] == "candidate_only" for p in series]
    stable = first_run(admitted, 3)
    return dict(first_close_frame=close, first_support=describe(first_run(admitted, 1)),
                first_three_frame_support=describe(stable),
                subsequent_loss_frames=[i for i in range(stable, close + 1) if not admitted[i]]
                if stable is not None else None,
                support_by_frame=[dict(frame=i, status=p["status"], support=p.get("support"))
                                  for i, p in enumerate(series)])


def run(folder, old, frozen, mask_dir, endpoints, out):
    training = folder / "training_manifest.json"
    train = read(training)
    capture, scene = folder / "capture_protocol.json", folder / "manifest.json"
    manifest, pred = sealed_predictions(frozen)
    plan = old / "planogram.json"
    if (read(manifest)["source_training_sha256"] != sha(training)
            or sha(capture) != train["capture_protocol_sha256"]
            or sha(scene) != read(capture)["source_scene_sha256"]
            or sha(plan) != "e51427ca154e596ddc3d5a3515dfb9db10a7a1a72ee049ba5e40dfe5132fa7be"):
        raise ValueError("Wrong frozen scene, training capture, or planogram")
    baseline = read(endpoints)
    mask_manifest = mask_dir / "blind_manifest.json"
    mm = read(mask_manifest)
    if (mm["used_truth"] is not False or mm["commands_sent"] != 0
            or mm["track_manifest_sha256"] != sha(manifest)
            or baseline["visual_manifest_sha256"] != sha(manifest)
            or baseline["proposer_sha256"] != sha(Path(__file__).with_name("depth_grasp_visual_pregrasp.py"))):
        raise ValueError("Not the same frozen visual pipeline")
    selected = {r["sku"]: r for r in baseline["rows"] if r["group"] == "train" and r["row"] == 1
                and r["initial"]["status"] == "grasp_band_unobserved"}
    if set(selected) != set(SKUS):
        raise ValueError("Changed short-can roster")
    records = {x["sha256"]: x for x in train["examples"]}
    masks = {x["source_sha256"]: x for x in mm["records"]}
    catalog = {r["sku"]: r for group in read(scene)["per_level_catalog"].values() for r in group}
    donor = old / "geometry/level_4_column_06.json"
    cal = read(donor)
    graph = read(plan)["graph"]
    rows = []
    for sku in SKUS:
        base = selected[sku]
        h = base["episode_sha256"]
        record, mr = records[h], masks[h]
        job = record["job"]
        if (job["sku"], job["row"], job["split"]) != (sku, 1, "train") or job["removed_front_actors"]:
            raise ValueError("Not the preserved original first row")
        source = Path(pred[h]["source"]).resolve(strict=True)
        mp = mask_dir / mr["predicted"]
        trace = folder / f"level_{job['level']}_column_{job['column']:02d}_row_1_trace.json"
        if (source.parent not in (folder.resolve(), old.resolve()) or sha(source) != h
                or mp.parent != mask_dir or (mr["sku"], mr["row"], mr["episode"]) != (sku, 1, source.name)
                or sha(mp) != mr["prediction_sha256"] or sha(mp) != base["mask_sha256"]
                or sha(trace) != base["trace_sha256"] or sha(donor) != base["anchor_sha256"]):
            raise ValueError("Episode, mask, trace, or anchor identity changed")
        slot = world_slot(cal["rows"][0]["initial_fingerprint"]["slot"],
                          plan_xz(graph, cal["sku"]), plan_xz(graph, sku))
        track = read_prediction(frozen, pred[h], source, job)
        steps = read(trace)["steps"]
        with np.load(source, allow_pickle=False) as raw, np.load(mp, allow_pickle=False) as mask:
            verify_steps(raw, steps)
            close = int(np.flatnonzero(raw["action"][:, 7] < -.5)[0])
            if (close != base["preclose"]["frame"] or len(track) != len(raw["stamp_s"])
                    or not np.allclose(np.diff(raw["stamp_s"]), .05, atol=1e-5)):
                raise ValueError("Unexpected pre-action timeline")
            series = list(support(raw, mask, track, slot, catalog[sku], close))
            for got, expected in zip((series[0], series[-1]), (base["initial"], base["preclose"])):
                if any(got.get(k) != expected.get(k) for k in ("status", "support")):
                    raise ValueError("Does not reproduce the sealed endpoint audit")
            rows.append(dict(sku=sku, episode_sha256=h, trace_sha256=sha(trace), mask_sha256=sha(mp),
                             **summarize(raw, steps, series)))
    write(out, dict(protocol="short_can_preclose_grasp_band_timing_v1", commands_sent=0,
                   collision_checked=False, expert_motion_only=True, source_endpoints_sha256=sha(endpoints),
                   code_sha256=sha(Path(__file__)), rows=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "old", "frozen", "mask_dir", "endpoints", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
