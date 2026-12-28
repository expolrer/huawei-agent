"""Compare measured end geometry with both catalog orientations, without actor pose."""

import numpy as np

from radial_pose import upright_to


def compare_ends(path, frame, observation, end_axis):
    import trimesh

    middle, axis, height = end_axis
    mesh = trimesh.load(path, force="scene").to_mesh()
    mesh.apply_translation([0., 0., -mesh.bounds[0, 2]])
    intersector = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
    with np.load(observation, allow_pickle=False) as obs:
        depth = obs["wrist_depth_m"]
        world_from_camera = obs["wrist_world_from_camera_cv"]
        k = obs["wrist_intrinsic_cv"]
    slot_from_camera = np.linalg.solve(frame, world_from_camera)
    camera_from_slot = np.linalg.inv(slot_from_camera)
    poses = []
    projected = []
    for sign in (-1, 1):
        rot = upright_to(sign * axis)
        origin = middle - height / 2. * sign * axis
        poses.append((origin, rot))
        verts = mesh.vertices @ rot.T + origin
        camera = verts @ camera_from_slot[:3, :3].T + camera_from_slot[:3, 3]
        if np.min(camera[:, 2]) < .075:
            return dict(status="catalog_crosses_near_bound")
        pixels = camera @ k.T
        projected.append(pixels[:, :2] / pixels[:, 2:3])
    projected = np.concatenate(projected)
    lo = np.maximum(np.floor(projected.min(0)).astype(int) - 3, [0, 0])
    hi = np.minimum(np.ceil(projected.max(0)).astype(int) + 4, depth.shape[::-1])
    if np.any(hi <= lo):
        return dict(status="catalog_out_of_view")
    ys, xs = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
    # Use exactly the same depth pixels for both signed hypotheses.
    z = depth[ys, xs].ravel()
    use = np.isfinite(z) & (z > 0.)
    samples = np.stack((xs.ravel()[use], ys.ravel()[use], np.ones(use.sum())))
    rays = np.linalg.solve(k, samples).T @ slot_from_camera[:3, :3].T
    measured = z[use]
    outputs = []
    for origin, rot in poses:
        eye = (slot_from_camera[:3, 3] - origin) @ rot
        hits, indices, _ = intersector.intersects_location(
            np.broadcast_to(eye, rays.shape).copy(), rays @ rot, multiple_hits=True)
        points = hits @ rot.T + origin
        camera = points @ camera_from_slot[:3, :3].T + camera_from_slot[:3, 3]
        order = np.argsort(camera[:, 2], kind="stable")
        _, first = np.unique(indices[order], return_index=True)
        nearest = order[first]
        predicted = np.full(len(samples.T), np.nan)
        axial = predicted.copy()
        predicted[indices[nearest]] = camera[nearest, 2]
        axial[indices[nearest]] = hits[nearest, 2]
        outputs.append((predicted, axial))
    (a, h1), (b, h2) = outputs
    discrepancy = abs(a - b)
    common = (np.isfinite(a) & np.isfinite(b)
              & (abs(measured - a) < .014) & (abs(measured - b) < .014))
    anchors = common & (discrepancy < .001)
    if anchors.sum() < 12:
        return dict(status="insufficient_common_depth", anchor_pixels=int(anchors.sum()))
    bias = float(np.median(measured[anchors] - (a[anchors] + b[anchors]) / 2.))
    # Rim differences must exceed noise and occur on the same physical end
    # even though its label reverses under the two hypotheses.
    ends = (((h1 < .013) & (h2 > height - .013))
            | ((h2 < .013) & (h1 > height - .013)))
    informative = common & ends & (discrepancy >= .002)
    count = int(informative.sum())
    report = dict(status="scored" if count >= 12 else "insufficient_distinguishing_depth",
                  anchor_pixels=int(anchors.sum()), common_surface_pixels=int(common.sum()),
                  distinguishing_end_pixels=count, shared_offset_m=bias,
                  scope="fixed visually estimated pose; scores alone do not admit a motion")
    if count:
        residuals = [abs(measured[informative] - prediction[informative] - bias) for prediction in (a, b)]
        report["negative_axis_median_abs_error_m"] = float(np.median(residuals[0]))
        report["positive_axis_median_abs_error_m"] = float(np.median(residuals[1]))
        report["negative_axis_win_fraction"] = float(np.mean(residuals[0] + .0005 < residuals[1]))
        report["positive_axis_win_fraction"] = float(np.mean(residuals[1] + .0005 < residuals[0]))
    return report
