"""Replay the measured lateral lead gate against immutable simulation telemetry."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from audit_direction_force import checked_json
from cola_supported_slide import MeasuredWristPath
from recovery import Rejected


def pick_pivot(document, station):
    trial, = document["trials"]
    if (document["aligned_stations_sha256"] != station or trial["case"] != "YogurtDrinkBottle"
            or trial["slot"] != [4, 12, 1] or trial["impulse"] != "yogurt_side_impulse_1.00"):
        raise ValueError("lead replay requires the original station, stock and physical side disturbance")
    return trial["active_view"]["physical"]["cola_supported_pivot"]


def replay(phase, axis, direction):
    path = MeasuredWristPath(direction, axis)
    record = dict(qualified_at=None, veto_at=None, sample_count=0)
    if phase["release_commands"] or not phase["last_support_substep"]["touching_deck"]:
        raise ValueError("archived tracking must come from a layer-supported grasp")
    for i, row in enumerate(phase["wrist_tracking"]["samples"], 1):
        record["sample_count"] = i
        try:
            path.observe(row["displacement_m"])
        except Rejected as exc:
            record.update(veto_at=i, reason=str(exc))
            break
        if path.lead_reached:
            record.update(qualified_at=i, lead_mm=1000. * direction * row["displacement_m"][0])
            break
    record["last_measurement"] = path.samples[-1]
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diagonal-sha256", required=True)
    p.add_argument("--diagonal-station", required=True)
    p.add_argument("--inboard-sha256", required=True)
    p.add_argument("--inboard-station", required=True)
    p.add_argument("--inboard", required=True, type=Path)
    a = p.parse_args()
    latest = pick_pivot(checked_json(sys.stdin.buffer.read(), a.diagonal_sha256), a.diagonal_station)
    prior = pick_pivot(checked_json(a.inboard.read_bytes(), a.inboard_sha256), a.inboard_station)
    stage = latest["first_aisle_relocation"]
    second = latest["replanned_followup"]["physical"]
    if stage["reason"] != "measured wrist left the checked slide corridor" or second["status"] != "inboard_measured_advance_confirmed":
        raise ValueError("expected one diagonal tracking stop and one verified straight lateral lead")
    axis = np.asarray(stage["direction_evidence"]["jaw_axis_shelf"])
    direction = latest["inboard_sign"]
    result = dict(status="offline_gate_replay", arm_commands=0,
                  failed_diagonal29=replay(stage, axis, direction),
                  completed_lateral29=replay(second, axis, direction),
                  short_lateral96=replay(prior, axis, direction),
                  source_sha256=[a.diagonal_sha256, a.inboard_sha256],
                  replay_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if result["failed_diagonal29"]["qualified_at"] is not None or result["completed_lateral29"]["qualified_at"] is None:
        raise ValueError("measured lead gate failed to discriminate the previously recorded trajectories")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
