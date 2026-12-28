"""Prepare open-hand, stopped observation probes from three verified recordings.

The retimed candidate has not executed. Historical visual and contact scores
apply only to the original prefix, not to the retimed path or its stop.
"""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from audit_depth_grasp_cans_discovery import SKUS
from audit_depth_grasp_frontlock import sha
from audit_depth_grasp_frontlock_cohort import read, sealed_predictions, write
from depth_grasp_offline_kinematics import ArmChain
from depth_grasp_recovery_handoff import brake_path, collision_probes
from depth_grasp_retime import ease_waypoints, envelope
from score_depth_grasp_frontlock_stock import verify_steps


def derive_stopped_probe(q, bounds):
    path = ease_waypoints(q[1:], q[0], 20, .65, 1.75, 429)
    path = np.vstack((path, path[-1]))
    speed, acceleration = envelope(path, q[0], 20)
    if (not np.allclose(path[-1], q[-1], atol=1e-6, rtol=0) or speed > .65
            or acceleration > 1.75 or np.any(q[0] < bounds[:, 0])
            or np.any(q[0] > bounds[:, 1]) or np.any(path < bounds[:, 0])
            or np.any(path > bounds[:, 1])):
        raise ValueError("Stopped probe violated the frozen numerical contract")
    return path, speed, acceleration


def run(folder, old, timing, frozen, ik, out):
    receipts = read(timing)
    model = read(ik)
    seal, prediction = sealed_predictions(frozen)
    scores = read(frozen / "scores.json")
    if (receipts["protocol"] != "short_can_preclose_grasp_band_timing_v1"
            or scores["blind_manifest_sha256"] != sha(seal)
            or model["urdf_sha256"] != "7e0cde537d35598b9a8f582fe21d689dbaf817c47c6f1ee730e4806b30a8602b"):
        raise ValueError("Mismatched timing, scoring, or frozen joint limits")
    if tuple(r["sku"] for r in receipts["rows"]) != SKUS:
        raise ValueError("Incomplete short-can roster")
    rated = {r["sku"]: r["frames"] for r in scores["episodes"] if r["group"] == "train" and r["row"] == 1}
    train = {r["sha256"]: r["job"] for r in read(folder / "training_manifest.json")["examples"]}
    bounds = ArmChain(model["gripper_chain"]).bounds
    rows, references = [], {}
    for r in receipts["rows"]:
        sku, h = r["sku"], r["episode_sha256"]
        job = train[h]
        if (job["sku"], job["row"], prediction[h]["sku"], prediction[h]["row"]) != (sku, 1, sku, 1):
            raise ValueError("Observation prefix changed target identity")
        source = Path(prediction[h]["source"]).resolve(strict=True)
        trace = folder / f"level_{job['level']}_column_{job['column']:02d}_row_1_trace.json"
        if (source.parent not in (old.resolve(), folder.resolve()) or sha(source) != h
                or sha(trace) != r["trace_sha256"]):
            raise ValueError("Changed episode or trace")
        steps = read(trace)["steps"]
        end = r["first_three_frame_support"]["frame"]
        if not 2 <= end < r["first_close_frame"] or len(rated[sku]) != len(steps):
            raise ValueError("Expected synchronized open-hand observation prefix")
        prefix = steps[:end]
        issues = [f["step"] for f in prefix if not f["completed_guard_step"] or f["contacts"]
                  or not f["event"] or f["event"]["held"] or f["event"]["target_neighbor_contact"]]
        labels = Counter(f["label"] for f in rated[sku][:end + 1])
        if issues or labels != {"target_supported": end + 1}:
            raise ValueError(f"Do not prepare an observation candidate from a rejected prefix: {sku}")
        with np.load(source, allow_pickle=False) as raw:
            verify_steps(raw, steps)
            if np.any(raw["action"][:end, 7] < 0):
                raise ValueError("Observation prefix contains a closing command")
            q = np.asarray(raw["state"][:end + 1, :7], float)
            open_command = float(raw["action"][0, 7])
        commanded = np.asarray([f["command_arm"] for f in prefix])
        references[sku] = commanded
        brake = brake_path(commanded[-2], commanded[-1], bounds)
        points = collision_probes(q[-1], commanded[-1], brake)
        stopped, speed, accel = derive_stopped_probe(q, bounds)
        rows.append(dict(sku=sku, actor=job["actor"], source_episode_sha256=h, source_trace_sha256=sha(trace),
                         original_visual_frames=dict(labels), original_guard_rejections=issues,
                         source_end_frame=end, original_open_command=open_command,
                         original_end_measured_peak_rad_s=float(20 * np.abs(q[-1] - q[-2]).max()),
                         original_end_tracking_offset_rad=float(np.abs(q[-1] - commanded[-1]).max()),
                         analytic_brake_ticks=len(brake),
                         analytic_brake_max_departure_from_measured_rad=float(np.abs(points - q[-1]).max()),
                         original_stop_probe_q=points.tolist(), stopped_candidate_q=stopped.tolist(),
                         start_measured_q=q[0].tolist(), planned_ticks=len(stopped),
                         planned_peak_rad_s=speed, planned_peak_rad_s2=accel,
                         executed=False, collision_checked=False, settled_visual_lock_checked=False))
    comparisons = []
    for a, b in combinations(SKUS, 2):
        n = min(len(references[a]), len(references[b]))
        delta = np.abs(references[a][:n] - references[b][:n])
        comparisons.append(dict(pair=[a, b], common_original_ticks=n, max_joint_delta_rad=float(delta.max())))
    write(out, dict(protocol="short_can_open_observation_stopped_probe_v1", commands_sent=0,
                   collision_checked=False, original_scores_sha256=sha(frozen / "scores.json"),
                   timing_sha256=sha(timing), urdf_report_sha256=sha(ik), code_sha256=sha(Path(__file__)),
                   rows=rows, matched_original_approach=comparisons))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "old", "timing", "frozen", "ik", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
