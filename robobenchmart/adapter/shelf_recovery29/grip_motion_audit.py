"""Separate wrist transport from payload slip in a recorded guarded simulation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def motion_terms(before_camera, after_camera, world_from_slot, start_slot, object_delta_slot):
    for matrix in (before_camera, after_camera, world_from_slot):
        if (np.shape(matrix) != (4, 4) or not np.isfinite(matrix).all()
                or not np.allclose(matrix[3], [0., 0., 0., 1.], atol=1e-6)
                or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-4)):
            raise ValueError("motion audit requires calibrated rigid transforms")
    slot_delta = np.linalg.solve(world_from_slot,
                                 after_camera @ np.linalg.solve(before_camera, world_from_slot))
    expected = (slot_delta @ np.r_[start_slot, 1.])[:3]
    rigid = expected - start_slot
    wrist_xyz = world_from_slot[:3, :3].T @ (after_camera[:3, 3] - before_camera[:3, 3])
    slip = object_delta_slot - rigid
    return dict(wrist_camera_translation_slot_m=wrist_xyz.tolist(),
                rotation_lever_at_payload_slot_m=(rigid-wrist_xyz).tolist(),
                rigid_transport_slot_m=rigid.tolist(), measured_payload_delta_slot_m=object_delta_slot.tolist(),
                payload_slip_relative_to_wrist_slot_m=slip.tolist())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", required=True, type=Path)
    cli.add_argument("--frame-report", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    archive = args.archive.resolve(strict=True)
    d = json.loads((archive / "disturbance_receipt.json").read_text())
    frame = json.loads(args.frame_report.read_text())
    reference = Path(frame["archive"])
    source = "shared_closed_rgbd.npz"
    if d["case"] != "CherrySodaCan" or sha(archive / source) != sha(reference / source):
        raise ValueError("turn archive and frame report do not describe the same closed-grasp calibration")
    closed = d["shared_close_trial"]
    step = closed["separating_step"]
    unload = step["supported_pivot_preview"]["guide_unload"]
    turn = unload["turn_after_unload"]
    closed_origin = np.asarray(closed["independent_closure_pose_samples"][-1])[:3, 3]
    at_unload = closed_origin + np.asarray(step["independent_execution_audit"]["target_delta_slot_m"])
    at_turn = at_unload + np.asarray(unload["execution"]["delta_slot_m"])
    frame_matrix = np.asarray(frame["world_from_slot"])
    captures = ("after_separating_step_rgbd.npz", "after_guide_unload_rgbd.npz", "after_unloaded_turn_rgbd.npz")
    wrist = []
    for file in captures:
        with np.load(archive / file, allow_pickle=False) as src:
            wrist.append(src["wrist_world_from_camera_cv"])
    peaks = turn.get("impulse_audit", {}).get("peak_contacts", [])
    guide = next((p for p in peaks if p["obstacle"] == "cola_guide_right_dock"
                  and "peak_point_position_world" in p), None)
    guide_point = None
    if guide is not None:
        end = np.r_[guide["peak_point_position_world"], 1.]
        before_world = wrist[1] @ np.linalg.solve(wrist[2], end)
        transport = np.linalg.solve(frame_matrix, end-before_world)[:3]
        guide_point = dict(peak_point_slot_m=np.linalg.solve(frame_matrix, end)[:3].tolist(),
                           rigid_transport_at_peak_contact_slot_m=transport.tolist())
    report = dict(archive=str(archive), same_closed_grasp_calibration=True,
                  guide_unload=motion_terms(wrist[0], wrist[1], frame_matrix, at_unload,
                                            np.asarray(unload["execution"]["delta_slot_m"])),
                  supported_turn=motion_terms(wrist[1], wrist[2], frame_matrix, at_turn,
                                              np.asarray(turn["independent_object_delta_slot_m"])),
                  guide_peak_point=guide_point,
                  capture_sha256={name: sha(archive / name) for name in captures},
                  independent_simulation_audit=True, motion_authorized=False)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
