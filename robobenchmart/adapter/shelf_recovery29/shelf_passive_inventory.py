"""Measure the original inventory and its passive motion without commanding an arm."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from full_shelf_recovery_probe import checked, matrix
from verified_shelf_variant import SHA


def observe_inventory(hold, shelf, target, before, settled, nominal, search, model, out, *, published):
    from sapien.physx import PhysxRigidDynamicComponent

    manifest = json.loads(checked(published / "manifest.json", SHA["manifest.json"]))
    products = hold.env.actors["products"]
    records = manifest["placement_records"]
    if set(products) != {r["actor"] for r in records}:
        raise ValueError("passive inventory must be the original full shelf")
    actors = [products[r["actor"]] for r in records]
    inverse = np.linalg.inv(matrix(shelf))

    def current():
        return np.stack([inverse @ matrix(a) for a in actors])

    initial = current()
    peaks = np.zeros(len(actors))
    peak_angle = np.zeros(len(actors))
    slots = []
    for record, item in zip(records, actors, strict=True):
        body = item._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
        slots.append(dict(sku=record["sku"], slot=[record["level"], record["column"], record["row"]],
                          actor=record["actor"], mass_kg=float(body.get_mass()),
                          size_m=np.subtract(record["collision_max_m"], record["collision_min_m"]).tolist()))
    windows = []
    for _ in range(16):
        anchor = current()
        recent = np.zeros(len(actors))
        for _ in range(12):
            hold.step()
            now = current()
            recent = np.maximum(recent, np.linalg.norm(now[:, :3, 3] - anchor[:, :3, 3], axis=1))
            peaks = np.maximum(peaks, np.linalg.norm(now[:, :3, 3] - initial[:, :3, 3], axis=1))
            delta = now[:, :3, :3] @ initial[:, :3, :3].transpose(0, 2, 1)
            peak_angle = np.maximum(peak_angle, np.rad2deg(Rotation.from_matrix(delta).magnitude()))
        index = int(np.argmax(recent))
        windows.append(dict(maximum_step_window_drift_m=float(recent[index]), actor=slots[index]["actor"]))
    for i, record in enumerate(slots):
        record.update(maximum_passive_drift_m=float(peaks[i]), maximum_passive_rotation_deg=float(peak_angle[i]),
                      final_tilt_deg=float(np.rad2deg(np.arccos(np.clip(now[i, 2, 2], -1., 1.)))))
    return dict(status="original_inventory_passive_window_measured", inventory=slots, windows=windows,
                station_hold=hold.report(), arm_commands=0, pose_overrides=0, truth_for_audit_only=True)
