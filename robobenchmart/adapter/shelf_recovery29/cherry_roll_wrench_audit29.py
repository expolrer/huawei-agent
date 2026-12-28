"""Record physics-only contact wrenches during the frozen supported-roll probe."""

import argparse
import json
from pathlib import Path
import runpy
import sys

import numpy as np


def impulse_wrench(points, pivot, dt):
    if not points:
        return np.zeros(3), np.zeros(3)
    xyz, impulse = map(np.asarray, zip(*points))
    return impulse.sum(axis=0) / dt, np.cross(xyz - pivot, impulse).sum(axis=0) / dt


def contact_points(guard, entity_names, dt):
    sides = {
        "left": entity_names(guard.env.agent.finger1_link),
        "right": entity_names(guard.env.agent.finger2_link),
        "deck": guard.deck,
    }
    groups = {role: [] for role in sides}
    for contact in guard.env.scene.get_contacts():
        pair = tuple(getattr(body, "entity", body).name for body in contact.bodies)
        if not set(pair) & guard.target_names:
            continue
        target_index = 0 if pair[0] in guard.target_names else 1
        role = next((k for k, names in sides.items() if pair[1 - target_index] in names), None)
        if role is None:
            continue
        for point in contact.points:
            position = np.asarray(point.position, dtype=float)
            impulse = np.asarray(point.impulse, dtype=float) * (1 if target_index == 0 else -1)
            if np.isfinite(position).all() and np.isfinite(impulse).all() and np.linalg.norm(impulse) > dt * .001:
                groups[role].append((position, impulse))
    return groups


def sample(guard, entity_names, matrix):
    dt = float(guard.env.scene.px.timestep)
    groups = contact_points(guard, entity_names, dt)
    if not groups["deck"]:
        return {"status": "no_deck_contact_points"}
    positions, impulses = map(np.asarray, zip(*groups["deck"]))
    pivot = np.average(positions, axis=0, weights=np.linalg.norm(impulses, axis=1))
    origin = matrix(guard.target)[:3, 3]
    axis = np.asarray(guard.lift_up)
    if float(impulses.sum(axis=0) @ axis) <= 0:
        return {"status": "deck_impulse_sign_unverified"}
    rows = {}
    for role, points in groups.items():
        force, moment = impulse_wrench(points, pivot, dt)
        _, at_origin = impulse_wrench(points, origin, dt)
        rows[role] = dict(points=len(points), force_world_n=force.tolist(),
                          moment_about_deck_centroid_nm=moment.tolist(),
                          moment_about_actor_origin_nm=at_origin.tolist())
    return dict(status="audited", target_world=matrix(guard.target).tolist(),
                palm_world=matrix(guard.palm).tolist(), deck_impulse_centroid_world_m=pivot.tolist(),
                upward_axis_world=axis.tolist(), wrenches=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--runner", type=Path, required=True)
    a, remaining = p.parse_known_args()
    from full_shelf_recipe_close96 import LiveGuard
    from full_shelf_active_view import entity_names
    from full_shelf_recovery_probe import matrix

    inspect = LiveGuard.inspect
    rows = []
    errors = []

    def audited_inspect(guard):
        inspect(guard)
        if guard.phase == "supported_roll" and not errors:
            try:
                rows.append(sample(guard, entity_names, matrix))
            except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
                errors.append(f"{type(exc).__name__}: {exc}")

    LiveGuard.inspect = audited_inspect
    sys.argv = [str(a.runner), *remaining]
    try:
        runpy.run_path(str(a.runner), run_name="__main__")
    finally:
        LiveGuard.inspect = inspect
        a.audit.write_text(json.dumps(dict(offline_truth_only=True, simulation_substeps=len(rows),
                                           audit_errors=errors, rows=rows),
                                      allow_nan=False, separators=(",", ":")) + "\n")
