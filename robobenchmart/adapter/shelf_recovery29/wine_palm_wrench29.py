"""Physics-only witness for the bottle's palm/deck load during a guarded experiment."""

import numpy as np

from cherry_roll_wrench_audit29 import impulse_wrench
from full_shelf_active_view import entity_names


def summarize_load(groups, dt):
    if not groups["deck"]:
        return dict(status="deck_contact_missing")
    positions, impulses = map(np.asarray, zip(*groups["deck"]))
    if impulses[:, 2].sum() <= 0.:
        return dict(status="deck_impulse_sign_unverified")
    pivot = np.average(positions, axis=0, weights=np.linalg.norm(impulses, axis=1))
    result = dict(status="audited", deck_centroid_shelf_m=pivot.tolist(), wrenches={})
    for role, points in groups.items():
        force, moment = impulse_wrench(points, pivot, dt)
        result["wrenches"][role] = dict(points=len(points), force_shelf_n=force.tolist(),
                                        moment_about_deck_centroid_nm=moment.tolist())
    return result


def sample_load(env, target, shelf, inverse):
    dt = float(env.scene.px.timestep)
    target_names, deck_names = entity_names(target), entity_names(shelf)
    groups = dict(palm=[], deck=[], other=[])
    for contact in env.scene.get_contacts():
        names = tuple(getattr(body, "entity", body).name for body in contact.bodies)
        indexes = [i for i, name in enumerate(names) if name in target_names]
        if len(indexes) != 1:
            continue
        index, = indexes
        counterpart = names[1 - index]
        role = "palm" if counterpart == "gripper_link" else "deck" if counterpart in deck_names else "other"
        for point in contact.points:
            position = np.asarray(point.position, dtype=float)
            impulse = np.asarray(point.impulse, dtype=float) * (1. if index == 0 else -1.)
            if not np.isfinite(position).all() or not np.isfinite(impulse).all() or np.linalg.norm(impulse) <= dt * .001:
                continue
            groups[role].append((inverse[:3, :3] @ position + inverse[:3, 3], inverse[:3, :3] @ impulse))
    return summarize_load(groups, dt)
