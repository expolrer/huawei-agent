"""Read-only shelf distance audit of archived approach, grip, carry and return knots."""

import fcl
import numpy as np, trimesh, xml.etree.ElementTree as E, json, glob, hashlib, sys
from scipy.spatial.transform import Rotation as R
from scipy.spatial import ConvexHull


def vec(e, k):
    return np.fromstring(e.get(k, "0 0 0"), sep=" ")


def origin(e):
    o = e.find("origin")
    m = np.eye(4)
    if o is not None:
        m[:3, :3] = R.from_euler("xyz", vec(o, "rpy")).as_matrix()
        m[:3, 3] = vec(o, "xyz")
    return m


def body(mesh):
    model = fcl.BVHModel()
    model.beginModel(len(mesh.faces), len(mesh.vertices))
    model.addSubModel(
        np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32)
    )
    model.endModel()
    return fcl.CollisionObject(model)


def nearest(shelf, link, z, radius):
    # Distance cannot decrease faster than the maximum displacement of any link point.
    travel = np.linalg.norm(np.diff(z[:, :3, 3], axis=0), axis=1)
    travel += radius * np.linalg.norm(np.diff(z[:, :3, :3], axis=0), axis=(1, 2))
    previous = -1.0
    best = np.inf
    for i, pose in enumerate(z):
        if i:
            previous -= travel[i - 1]
            if previous > best + 0.000001:
                continue
        link.setTransform(fcl.Transform(pose[:3, :3].copy(), pose[:3, 3].copy()))
        result = fcl.DistanceResult()
        previous = fcl.distance(
            link, shelf, fcl.DistanceRequest(enable_nearest_points=True), result
        )
        if not np.isfinite(previous):
            raise ValueError("invalid distance")
        if previous <= 0:
            return 0.0, i, None
        if previous < best:
            best = previous
            sample = i
            at = np.round(np.array(result.nearest_points[1]) * 1000, 2).tolist()

    return round(1000 * best, 4), sample, at


def compound(parts):
    return trimesh.util.concatenate([trimesh.convex.convex_hull(np.asarray(x)) for x in parts])


def opening_clearance(parts, pose, travel, obstacle):
    """Sweep each convex finger part in a straight line at the archived hover."""
    def clearance(fraction):
        meshes = []
        for part in parts:
            start = np.asarray(part) @ pose[:3, :3].T + pose[:3, 3]
            meshes.append(np.vstack([start, start + fraction * travel]))
        sweep = body(compound(meshes))
        return nearest(obstacle, sweep, np.eye(4)[None], 0)[0]

    gap = clearance(1)
    if gap > 0:
        return gap, None
    lo, hi = 0., 1.
    for _ in range(14):
        mid = (lo + hi) / 2
        if clearance(mid) == 0:
            hi = mid
        else:
            lo = mid
    return gap, round(hi * np.linalg.norm(travel) * 1000, 3)


def neighbor_scene(root, reference, trial, measured=None):
    """Post-run only: use physical outer hulls at rest, correcting measured translations."""
    if json.load(open(root + "/vision/row_gap3.json")) != json.load(
        open(reference + "/vision/row_gap3.json")
    ):
        raise ValueError("shelf revision mismatch")
    (path,) = glob.glob(reference + "/vision/*_tip/motion.npz")
    audit = trial["neighbor_audit"]
    frame = np.asarray(trial["shelf_from_world"])
    with np.load(path) as archive:
        names = archive["names"].tolist()
        if len(names) != 108 or len(set(names)) != 108 or audit["target"] not in names:
            raise ValueError("invalid inventory")
        if not np.allclose(frame @ archive["shelf"], np.eye(4), atol=1e-5):
            raise ValueError("frame mismatch")
        poses = frame @ archive["poses"][300]
        for item in audit["items"]:
            if item["name"] == audit["target"]:
                continue
            pose = poses[names.index(item["name"])]
            observed = item["after_disturbance"]
            point = (frame @ np.r_[observed["position_world_m"], 1])[:3]
            if (
                np.linalg.norm(point - pose[:3, 3]) > 1e-5
                or observed["tilt_to_gravity_deg"] > 0.1
            ):
                raise ValueError("neighbor not at reference")
            pose[:3, 3] = point
        if measured is not None:
            if set(measured["poses"]) != set(names) or measured["target"] != audit["target"]:
                raise ValueError("posthoc inventory mismatch")
            poses = np.asarray([measured["poses"][n] for n in names])
            if not np.isfinite(poses).all() or poses.shape != (108, 4, 4):
                raise ValueError("invalid snapshot")
        stock = []
        for idx, name in enumerate(names):
            hull = trimesh.convex.convex_hull(archive[f"v{idx}"])
            if name == audit["target"]:
                payload = hull if measured is None else compound(measured["parts"])
            else:
                stock.append(hull.apply_transform(poses[idx]))
    return body(trimesh.util.concatenate(stock)), payload


def arm_pairs(js, frames, measured, target_frames, label):
    """Offline relative-frame distances, excluding parent joints and intended pad contact."""
    names = [j.find("child").get("link") for j in js]
    parents = [j.find("parent").get("link") for j in js]
    shapes = [compound(measured["hand"][n]) for n in names]
    shapes.append(compound(measured["parts"]))
    meshes = list(map(body, shapes))
    radii = [np.linalg.norm(shape.vertices, axis=1).max() for shape in shapes]
    names.append("payload")
    frames = [*frames, target_frames]
    if len({len(f) for f in frames}) != 1 or len(js) != 10:
        raise ValueError("incomplete arm samples")
    if "station" in measured:
        fixed = measured["station"]["fixed"]
        groups = {}
        rows = []
        for i, name in enumerate(names):
            # Only shoulder_pan_link is mounted directly on the moving mast.
            exclude = parents[i] if i < len(js) else None
            exclude = exclude if exclude in fixed else None
            if exclude not in groups:
                groups[exclude] = body(compound([part for k, parts in fixed.items()
                                                 if k != exclude for part in parts]))
            gap, index, _ = nearest(groups[exclude], meshes[i], frames[i], radii[i])
            rows.append((name, gap, index))
        print("fixed-body", label, rows, flush=True)
        name, gap, index = min(rows, key=lambda row: row[1])
        i = names.index(name)
        distances = []
        for part, pieces in fixed.items():
            if i < len(js) and part == parents[i]:
                continue
            distance, _, _ = nearest(body(compound(pieces)), meshes[i],
                                     frames[i][index:index+1], radii[i])
            distances.append((distance, part))
        if abs(min(distances)[0] - gap) > 0.001:
            raise ValueError("station part distance mismatch")
        print("nearest station part", label, name, min(distances), index, flush=True)
    checks = {"arm": [], "payload": []}
    for i in range(len(js)):
        inverse = np.linalg.inv(frames[i])
        for j in range(i + 1, len(frames)):
            payload = j == len(js)
            if payload:
                if "finger" in names[i]:
                    continue
            elif parents[j] == names[i] or parents[i] == names[j]:
                continue
            relative = inverse @ frames[j]
            # Rigid pairs need only one distance query.
            if np.max(np.abs(relative - relative[0])) < 1e-10:
                relative = relative[:1]
            meshes[i].setTransform(fcl.Transform())
            gap, index, _ = nearest(meshes[i], meshes[j], relative, radii[j])
            checks["payload" if payload else "arm"].append((gap, names[i], names[j], index))
    for kind, rows in checks.items():
        print("pairs", label, kind, len(rows), min(rows), "intersections",
              [v for v in rows if v[0] == 0], flush=True)


def approach_pairs(js, base, mats, measured, grip, stop, jaws, closed):
    pose = np.array(measured["poses"][measured["target"]])
    indices = np.r_[0:grip, np.full(21, grip), grip + 1:stop + 1]
    frames = [base @ m[indices] for m in mats[:8]]
    pull = min(jaws[0] - closed) - 0.005
    if pull < 0:
        raise ValueError("insufficient finger travel")
    weights = np.r_[np.minimum(np.arange(grip+1)/200, 1), np.linspace(1,0,21)[1:]]
    for joint, m in zip(js[8:], mats[8:]):
        z = base @ m[:len(indices)]
        z[:len(weights),:3,3] -= (z[:len(weights),:3,:3] @ vec(joint.find("axis"), "xyz")) * pull * weights[:,None]
        frames.append(z)
    target = frames[7] @ np.linalg.solve(frames[7][grip], pose)
    target[:grip] = pose
    arm_pairs(js, frames, measured, target, "approach-and-carry")


def landing_probe(
    js, base, poses, count, q, stock, payload, shelf, target_pose, jaws, front, u, floor,
    measured=None, extra_yaw=6
):
    """Offline only. Do not export arm commands or use measured neighbor poses in IK."""
    from scipy.optimize import least_squares

    def fk(angles):
        links = []
        frame = base.copy()
        for i, joint in enumerate(js[:8]):
            frame = frame @ origin(joint)
            if i < 7:
                rot = R.from_rotvec(angles[i] * vec(joint.find("axis"), "xyz"))
                frame[:3, :3] = frame[:3, :3] @ rot.as_matrix()
            links.append(frame)
        return np.stack(links)

    def solve(seed, goal):
        def residual(node):
            tip = fk(node)[-1]
            return np.r_[
                tip[:3, 3] - goal[:3, 3],
                R.from_matrix(tip[:3, :3].T @ goal[:3, :3]).as_rotvec(),
                0.0001 * (node - seed),
            ]

        result = least_squares(residual, seed, gtol=1e-12)
        if not result.success or np.linalg.norm(result.fun[:6]) > 1e-6:
            raise ValueError("IK mismatch")
        for angle, joint in zip(result.x, js):
            if joint.get("type") == "revolute":
                limit = joint.find("limit")
                if not float(limit.get("lower")) <= angle <= float(limit.get("upper")):
                    raise ValueError("joint limit")
        return result.x

    grip = count[1]
    tool = np.linalg.solve(base @ poses[grip], target_pose)
    start = q[count[-2] :: 20]
    path = []
    for seed, t in zip(start, np.linspace(0, 1, len(start))):
        goal = fk(seed)[-1]
        bottle = goal @ tool
        bottle[:3, :3] = (
            R.from_euler("z", extra_yaw * t * t * (3 - 2 * t), degrees=True).as_matrix()
            @ bottle[:3, :3]
        )
        path.append(solve(seed, bottle @ np.linalg.inv(tool)))
    hover = fk(path[-1])[-1]
    held = hover @ tool
    drop = (payload.vertices @ held[2, :3]).min() + held[2, 3] - floor
    if not 0 < drop < 0.006:
        raise ValueError(("unexpected hover", drop))
    for dz in np.linspace(0, drop, 9)[1:]:
        goal = hover.copy()
        goal[2, 3] -= dz
        path.append(solve(path[-1], goal))
    path = np.asarray(path)
    dense = np.vstack(
        [
            path[0],
            (
                path[:-1, None]
                + np.diff(path, axis=0)[:, None] * np.arange(1, 21)[None, :, None] / 20
            ).reshape(-1, 7),
        ]
    )
    d = np.diff(dense, axis=0)
    print(
        "extra yaw", extra_yaw,
        "drop",
        drop * 1000,
        "rate",
        abs(d).max() * 20,
        "acc",
        abs(np.diff(d, axis=0)).max() * 400,
    )
    links = np.stack([fk(node) for node in dense])
    hand = links[:, -1]
    if measured is not None:
        payload = compound(measured["parts"])
        tool = np.linalg.solve(base @ poses[grip], measured["poses"][measured["target"]])
    radius = np.linalg.norm(payload.vertices, axis=1).max()
    landed = hand[-1] @ tool
    print("lowest relative to support mm", 1000*((payload.vertices @ landed[2,:3]).min()+landed[2,3]-floor))
    print(
        "target-stock",
        nearest(stock, body(payload), hand @ tool, radius),
        "base",
        landed[:3, 3],
    )
    obj = body(payload)
    obj.setTransform(fcl.Transform(landed[:3, :3].copy(), landed[:3, 3].copy()))
    withdraw = [path[-1]]
    for mm_back in range(2, 142, 2):
        away = hand[-1].copy()
        away[:2, 3] -= mm_back * 0.001 * away[:2, 2]
        withdraw.append(solve(withdraw[-1], away))
    back = np.asarray(withdraw)
    back = (
        back[:-1, None]
        + np.diff(back, axis=0)[:, None] * np.arange(1, 21)[None, :, None] / 20
    ).reshape(-1, 7)
    tail = np.stack([fk(node) for node in back])
    print(
        "withdraw",
        np.max(abs(np.diff(back, axis=0))) * 20,
        np.max(abs(np.diff(back, n=2, axis=0))) * 400,
    )
    pair_frames = []
    for i, joint in enumerate(js):
        name = joint.find("child").get("link")
        e = u.find("link[@name='%s']/collision" % name)
        mesh = e.find("geometry/mesh")
        v = trimesh.load(mesh.get("filename"), force="mesh").vertices
        v = v[ConvexHull(v).vertices] * np.fromstring(
            mesh.get("scale", "1 1 1"), sep=" "
        )
        local = origin(e)
        if measured is not None:
            shape = compound(measured["hand"][name])
            link = body(shape)
            v = shape.vertices
            local = np.eye(4)
        else:
            link = body(trimesh.convex.convex_hull(v))
        rad = np.linalg.norm(v, axis=1).max()
        if i < 8:
            z = np.concatenate([links[:, i], tail[:, i]]) @ local
        else:
            jaw = np.r_[
                np.full(len(hand), jaws[-1, i - 8]),
                np.linspace(jaws[-1, i - 8], jaws[0, i - 8], 81)[1:],
                np.full(len(back), jaws[0, i - 8]),
            ]
            palm = np.concatenate([hand, np.tile(hand[-1], (80, 1, 1)), tail[:, -1]])
            offset = np.tile(origin(joint), (len(jaw), 1, 1))
            offset[:, :3, 3] += jaw[:, None] * vec(joint.find("axis"), "xyz")
            z = palm @ offset @ local
            if measured is not None:
                closed = z[len(hand)-1]
                travel = z[len(hand)+79,:3,3] - closed[:3,3]
                print("sweep", name, opening_clearance(measured["hand"][name], closed, travel, stock))
        if measured is not None:
            pair_frames.append(z if i >= 8 else np.concatenate(
                [z[:len(hand)], np.tile(z[len(hand)-1], (80,1,1)), z[len(hand):]]))
        a = nearest(stock, link, z, rad)
        b = nearest(shelf, link, z, rad)
        c = nearest(
            obj, link, z[len(hand) + 79 :] if i >= 8 else z[len(hand) - 1 :], rad
        )
        print(
            name,
            a[:2],
            b[:2],
            c[:2],
            round(1000 * (front - max(v @ z[-1, 1, :3] + z[-1, 1, 3])), 2),
            flush=True,
        )


    if measured is not None:
        carried = np.concatenate([hand @ tool, np.tile(landed, (80+len(back),1,1))])
        arm_pairs(js, pair_frames, measured, carried, "landing-plus-%d" % extra_yaw)


def audit(root, reference=None, landing=False, snapshot=None, station=None):
    (f,) = glob.glob(root + "/vision/*_tip/dry_grasp.json")
    raw = open(f, "rb").read()
    s = json.loads(raw)
    t = json.load(open(root + "/vision/full_shelf_visual_readback.json"))["trials"][0]
    u = E.parse(root + "/vision/fetch_basket_lift800.urdf")
    js = [
        u.find("joint[@name='%s']" % n)
        for n in t["station"]["arm_joints"] + ["gripper_axis"]
    ]
    r = s["candidates"][s["checked_recipe"]["candidate_index"]]
    p = r["carry_preview"]
    approach = np.asarray(r["approach"]["arm_path_rad"])
    paths = [
        approach,
        *map(np.asarray, p["prefix_arm_paths_rad"]),
        np.asarray(p["arm_path_rad"]),
    ]
    qs = np.vstack([s["arm_seed_measured_rad"], *paths])
    q = np.vstack(
        [
            qs[0],
            (
                qs[:-1, None]
                + np.diff(qs, axis=0)[:, None] * np.arange(1, 21)[None, :, None] / 20
            ).reshape(-1, 7),
        ]
    )
    count = np.cumsum([0] + list(map(len, paths))) * 20
    mats = []
    m = np.eye(4)
    for i, j in enumerate(js):
        m = m @ origin(j)
        if i < 7:
            a = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
            a[:, :3, :3] = R.from_rotvec(
                q[:, i, None] * vec(j.find("axis"), "xyz")
            ).as_matrix()
            m = m @ a
        mats.append(m)
    ref = np.asarray(
        r["shelf_arm_frames"]["entered_frames"]["gripper_link"]["shelf_from_frame"]
    )
    base = ref @ np.linalg.inv(mats[-1][count[1]])
    errors = []
    for idx, entry in enumerate(p["shelf_arm_prefix"], 1):
        a = entry["shelf_arm_frames"]["entered_frames"].get("gripper_link")
        if a:
            errors.append(
                abs(
                    base @ mats[-1][count[idx] + 10 * a["sample"]]
                    - a["shelf_from_frame"]
                ).max()
            )
    print(
        root,
        hashlib.sha256(raw).hexdigest()[:10],
        len(q),
        len(errors),
        max(errors, default=None),
    )
    if not errors or max(errors) > 0.0001:
        raise ValueError("FK discrepancy")
    deck = trimesh.load(
        root + "/vision/scene/shelf_metal_lateral_gap2.glb", force="scene"
    ).to_mesh()
    chosen = (
        (deck.area_faces > 0.1)
        & (deck.face_normals[:, 2] > 0.99)
        & (
            abs(deck.triangles_center[:, 2] - t["nominal_box_shelf_m"][0][2] - 0.004)
            < 0.003
        )
    )
    front = deck.triangles[chosen, :, 1].min()
    print("front", front)
    shelf = body(deck)
    grip = count[1]
    jaws = np.vstack(
        [
            np.tile(s["jaw_seed_measured_m"], (grip, 1)),
            np.linspace(s["jaw_seed_measured_m"], p["start_closed_jaws_m"], 21),
            np.tile(p["start_closed_jaws_m"], (len(q) - grip - 1, 1)),
        ]
    )
    palm = mats[-1]
    for idx, side in enumerate(("l", "r")):
        j = u.find("joint[@name='%s_gripper_finger_joint']" % side)
        assert j.find("parent").get("link") == "gripper_link"
        transform = np.tile(origin(j), (len(jaws), 1, 1))
        transform[:, :3, 3] += jaws[:, idx, None] * vec(j.find("axis"), "xyz")
        js.append(j)
        mats.append(
            palm[np.r_[0:grip, np.full(21, grip), grip + 1 : len(q)]] @ transform
        )
    sku = t["case"]
    target_mesh = trimesh.load(
        root + "/vision/scene/bottles/" + sku + ".glb", force="scene"
    ).to_mesh()
    target = body(target_mesh.convex_hull)
    target_pose = np.array(s["checked_recipe"]["visual_pose_shelf"])
    target.setTransform(
        fcl.Transform(target_pose[:3, :3].copy(), target_pose[:3, 3].copy())
    )
    if reference:
        measured = None
        if snapshot:
            with open(snapshot + "/vision/" + sku + "_tip/posthoc_geometry.json") as stream:
                measured = json.load(stream)
            if station:
                with open(station + "/vision/" + sku + "_tip/station_shapes.json") as stream:
                    fixed = json.load(stream)
                delta = np.max(np.abs(np.asarray(fixed["torso"]) - base))
                print("station alignment", sku, delta, flush=True)
                if (fixed["case"] != sku or len(fixed["fixed"]) != 11
                        or sum(map(len, fixed["fixed"].values())) != 19
                        or not np.isfinite(delta) or delta > 1e-4):
                    raise ValueError("inconsistent stationary collision archive")
                measured["station"] = fixed
            target_pose = np.asarray(measured["poses"][measured["target"]])
            if np.linalg.norm(target_pose[:3, 3] - t["samples"][-1]["target_root_shelf_m"]) > 1e-5:
                raise ValueError("different fallen target")
        stock, payload = neighbor_scene(root, reference, t, measured)
        if measured is not None:
            approach_pairs(js, base, mats, measured, grip, count[-2] if landing else count[-1],
                           jaws, p["start_closed_jaws_m"])
        if landing:
            if (
                sku != "YogurtDrinkBottle"
                or hashlib.sha256(raw).hexdigest()
                != "b8f0896eaca485384d6ab367d61eb4bdf68fd674d09dc15fd021f4a2fb848688"
            ):
                raise ValueError(
                    "landing comparison requires the archived yogurt route"
                )
            if measured is not None:
                # Plan from the unchanged nominal hull and vision estimate for both cases.
                _, payload = neighbor_scene(root, reference, t)
                target_pose = np.array(s["checked_recipe"]["visual_pose_shelf"])
            args = (
                js,
                base,
                palm,
                count,
                q,
                stock,
                payload,
                shelf,
                target_pose,
                jaws,
                front,
                u,
                deck.triangles[chosen, :, 2].max(),
            )
            if measured is not None:
                landing_probe(*args, measured=measured, extra_yaw=0)
            return landing_probe(*args, measured=measured)
        held = base @ palm[grip:] @ np.linalg.solve(base @ palm[grip], target_pose)
        print(
            "payload vs stock",
            nearest(
                stock,
                body(payload),
                held,
                np.linalg.norm(payload.vertices, axis=1).max(),
            ),
            flush=True,
        )
    first = 0 if reference else 4
    for j, m in zip(js[first:], mats[first:]):
        name = j.find("child").get("link")
        e = u.find("link[@name='%s']/collision" % name)
        mesh = e.find("geometry/mesh")
        v = trimesh.load(mesh.get("filename"), force="mesh").vertices
        v = v[ConvexHull(v).vertices] * np.fromstring(
            mesh.get("scale", "1 1 1"), sep=" "
        )
        z = base @ m @ origin(e)
        if reference:
            if measured is not None:
                physical = compound(measured["hand"][name])
                v = np.asarray(physical.vertices)
                link = body(physical)
                z = base @ m
            else:
                link = body(trimesh.convex.convex_hull(v))
            radius = np.linalg.norm(v, axis=1).max()
            if "finger" in name:
                start = np.asarray(s["jaw_seed_measured_m"])
                pull = min(start - p["start_closed_jaws_m"]) - 0.005
                if pull < 0:
                    raise ValueError("insufficient finger travel")
                progress = np.minimum(np.arange(grip + 1) / 200, 1)
                weights = np.r_[progress, np.linspace(1, 0, 21)[1:]]
                z[: grip + 21, :3, 3] -= (
                    (base[:3, :3] @ m[: grip + 21, :3, :3] @ vec(j.find("axis"), "xyz"))
                    * pull
                    * weights[:, None]
                )
            print(name, nearest(stock, link, z, radius), flush=True)
            if measured is not None:
                print("deck", name, nearest(shelf, link, z, radius), flush=True)
                if "finger" in name:
                    side = 0 if name.startswith("l_") else 1
                    travel = (jaws[0, side] - jaws[-1, side]) * (
                        base[:3, :3] @ palm[-1, :3, :3] @ vec(j.find("axis"), "xyz")
                    )
                    for label, obstacle in (("stock", stock), ("deck", shelf)):
                        print("opening", name, label, round(1000*np.linalg.norm(travel), 3),
                              opening_clearance(measured["hand"][name], z[-1], travel, obstacle))
            continue
        travel = (z[:, 1, :3] @ v.T).max(axis=1) + z[:, 1, 3]
        mx = travel.argmax()
        d, idx, point = nearest(
            shelf,
            body(trimesh.convex.convex_hull(v)),
            z,
            np.linalg.norm(v, axis=1).max(),
        )
        print(name, round((front - travel[mx]) * 1000, 2), d, idx, point, flush=True)
        if "finger" not in name:
            continue
        link = body(trimesh.convex.convex_hull(v))
        radius = np.linalg.norm(v, axis=1).max()
        start = np.array(s["jaw_seed_measured_m"])
        end = np.array(p["start_closed_jaws_m"])
        print("stroke", np.round((start - end) * 1000, 2))
        for gap in (None, 7, 5, 3):
            mm = 0 if gap is None else 1000 * min(start - end) - gap
            if mm < 0:
                continue
            trial = m[: grip + 21].copy()
            progress = np.minimum(np.arange(grip + 1) / 200, 1)
            pull = np.r_[progress, np.linspace(1, 0, 21)[1:]]
            trial[:, :3, 3] -= (
                (trial[:, :3, :3] @ vec(j.find("axis"), "xyz"))
                * (mm / 1000)
                * pull[:, None]
            )
            z = base @ trial @ origin(e)
            a, idx, _ = nearest(shelf, link, z, radius)
            b, k, _ = nearest(target, link, z[: grip + 1], radius)
            print(name[0], gap, round(mm, 2), a, idx, b, k, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--stock-reference")
    parser.add_argument("--snapshot")
    parser.add_argument("--station")
    parser.add_argument("--yogurt-landing", action="store_true")
    parser.add_argument("roots", nargs="+")
    args = parser.parse_args()
    if args.station and not args.snapshot:
        parser.error("station requires snapshot")
    if args.snapshot and not args.stock_reference:
        parser.error("snapshot requires stock reference")
    if args.yogurt_landing and not args.stock_reference:
        parser.error("landing comparison needs --stock-reference")
    for root in args.roots:
        audit(root, args.stock_reference, args.yogurt_landing, args.snapshot, args.station)
