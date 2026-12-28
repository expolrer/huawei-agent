"""Find an in-lane intermediate rest without changing the shelf or stock."""

from collections import Counter
from itertools import product

import numpy as np

from local_righting import match_deck_contact
from shared_exit import make_poses


def front_band(radius):
    mid = .003 + radius
    return mid - radius / 2., mid + radius / 2.


def screen_side_rest(scene, model, lateral):
    """A cylinder can rest on its side; an unsupported tilted pose is not a rest."""
    radius = float(model.radius.max())
    y0, y1 = front_band(radius)
    x = np.unique(np.r_[np.mean(lateral), lateral])
    y = np.linspace(y0 + .002, y1 - .002, 3)
    accepted = []
    rejected = Counter()
    sampled = 0
    for x0, y0, angle in product(x, y, (0., 30., 60., 90., 120., 150.)):
        a = np.deg2rad(angle)
        center = [x0, y0, radius]
        axis = np.array([np.cos(a), np.sin(a), 0.])
        for sign, nominal in enumerate(make_poses(center, axis, float(model.z[-1]))):
            sampled += 1
            contact = match_deck_contact(scene, nominal)
            if contact is None:
                for obj in scene.contacts(nominal):
                    if "feed_level_dock" not in obj["obstacle"]:
                        rejected[obj["obstacle"]] += 1
                rejected["no_dock_only_boundary"] += 1
                continue
            pose, _ = contact
            # Score an above-surface, collision-free start for a physics settle
            # test. No penetration is injected into the dynamic scene.
            hover = pose.copy()
            hover[2, 3] += .001
            offsets = ([0., 0., 0.], [.002, 0., 0.], [-.002, 0., 0.],
                       [0., .002, 0.], [0., -.002, 0.])
            collisions = []
            for offset in offsets:
                test = hover.copy()
                test[:3, 3] += offset
                collisions.extend(c["obstacle"] for c in scene.contacts(test))
            if collisions:
                rejected.update(set(collisions))
                rejected["insufficient_2mm_margin"] += 1
                continue
            accepted.append(dict(center_xy_m=[float(x0), float(y0)], angle_deg=angle, sign=sign,
                                 hover_pose_slot=hover.tolist()))
    mid_x = float(np.mean(lateral))
    mid_y = .003 + radius
    accepted.sort(key=lambda c: np.linalg.norm(np.subtract(c["center_xy_m"], [mid_x, mid_y])))
    return dict(status="static_candidates_found" if accepted else "no_qualified_side_rest",
                candidates=accepted, rejected=dict(rejected), sampled=sampled,
                detection_center_band_m=front_band(radius))


def score_side_rest(samples, model):
    """Offline audit only: confirm 20 consecutive unheld deck-supported ticks."""
    from scipy.spatial.transform import Rotation

    if len(samples) < 20:
        return dict(status="side_rest_not_verified", detail="fewer than 20 consecutive samples")
    window = samples[-20:]
    pose = np.asarray([s["pose_slot"] for s in window])
    centers = pose[:, :3, 3] + pose[:, :3, 2] * model.z[-1] / 2.
    rot = Rotation.from_matrix(pose[:, :3, :3])
    drift = float(np.linalg.norm(centers - centers[-1], axis=1).max())
    rotation = float(np.rad2deg((rot[-1].inv() * rot).magnitude().max()))
    y0, y1 = front_band(model.radius.max())
    supported = all(s["only_deck_contact"] for s in window)
    in_lane = bool(np.all(abs(centers[:, 0]) <= .013) and np.all((centers[:, 1] >= y0) & (centers[:, 1] <= y1)))
    horizontal = bool(np.max(abs(pose[:, 2, 2])) <= np.sin(np.deg2rad(8.)))
    if supported and in_lane and horizontal and drift <= .0012 and rotation <= .8:
        status = "independent_side_rest_verified"
    else:
        status = "side_rest_not_verified"
    return dict(status=status, only_deck_contact=supported, in_lane=in_lane, horizontal=horizontal,
                drift_m=drift, rotation_deg=rotation, last_center_slot_m=centers[-1].tolist())
