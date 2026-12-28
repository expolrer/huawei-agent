"""Screen upright placements without shifting the shelf or other stock."""

from itertools import product

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from cola_supported_pivot import blocked_contacts, check_payload_path, collision_support_points, verify_deck_faces
from recovery import Rejected
from screen_supported_roll_arm96 import slot_geometry
from short_bottle_supported import verified_flat_deck_witness
from wine_deck_support29 import footprint, polygon_margin, support_region


def clipped_support_margin(mesh, pose, cell, mass_points):
    vertices = mesh.vertices @ pose[:3, :3].T + pose[:3, 3]
    lowest, on_deck = support_region(vertices, mesh.edges_unique, cell.front, .001)
    _, whole = support_region(vertices, mesh.edges_unique, -np.inf, .001)
    if (lowest is None or abs(lowest - cell.floor) > .0005 or len(on_deck) < 3 or len(whole) < 3
            or np.linalg.matrix_rank(on_deck - on_deck.mean(axis=0), tol=1e-9) < 2
            or np.linalg.matrix_rank(whole - whole.mean(axis=0), tol=1e-9) < 2
            or np.any(on_deck[:, 0] < cell.x_min + .002) or np.any(on_deck[:, 0] > cell.x_max - .002)
            or np.any(on_deck[:, 1] > cell.back - .002)):
        raise Rejected("no resolved clipped support inside the intended shelf cell")
    area_ratio = float(ConvexHull(on_deck).volume / ConvexHull(whole).volume)
    centers = mass_points @ pose[:3, :3].T + pose[:3, 3]
    margins = [polygon_margin(on_deck, p[:2]) for p in centers]
    if (area_ratio < .98 or any(value is None or value < .008 for value in margins)):
        raise Rejected("clipped support lacks 98% area or an 8 mm center-of-mass margin")
    return dict(support_fraction=area_ratio, min_center_margin_m=min(margins),
                deck_relative_m=float(lowest - cell.floor))


def audit_clipped_support(checker, target, cell, meshes, gravity_probes, witness):
    support = []
    try:
        for dx, dy in ((0., 0.), (-.001, 0.), (.001, 0.), (0., -.001), (0., .001),
                       (-.001, -.001), (-.001, .001), (.001, -.001), (.001, .001)):
            pose = target.copy()
            pose[:2, 3] += [dx, dy]
            if slot_geometry(checker, pose):
                faces = blocked_contacts(checker.scene, pose, sample_limit=None)
                if not faces:
                    raise Rejected("clipped support contact cannot be assigned to the deck")
                verify_deck_faces(faces, cell.floor, flat_mesh_witness=witness)
            support.append([clipped_support_margin(mesh, pose, cell, gravity_probes) for mesh in meshes])
    except Rejected as exc:
        return dict(qualified=False, reason=str(exc), checked=len(support))
    return dict(qualified=True, checked=len(support),
                min_area_fraction=min(s["support_fraction"] for row in support for s in row),
                min_com_margin_m=min(s["min_center_margin_m"] for row in support for s in row))


def screen_upright_positions(checker, package, model, cell, nominal, *, deck_mesh, asset, clipped_probe=False):
    import trimesh

    mesh = trimesh.load(deck_mesh, force="scene").to_mesh()
    body = trimesh.load(asset, force="scene").to_mesh()
    body.apply_translation([0., 0., -body.bounds[0][2]])
    witness, confirmed = verified_flat_deck_witness(mesh, cell)
    hull = collision_support_points(checker.scene)
    convex = trimesh.Trimesh(vertices=hull, faces=ConvexHull(hull).simplices, process=False) if clipped_probe else None
    catalog = model.support_points(144)
    limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
    home = np.asarray(nominal)[:, :2].mean(axis=0)
    trials = []
    baseline = np.array([0., 0., 1.])
    axis = package[:3, 2]
    swing = np.cross(axis, baseline)
    angle = np.arctan2(np.linalg.norm(swing), axis[2])
    upright = Rotation.from_rotvec(angle * swing / np.linalg.norm(swing)).as_matrix() @ package[:3, :3]
    gravity_probes = np.c_[np.zeros((5, 2)), np.linspace(.28, .60, 5) * model.z[-1]]
    grid = product((0., -4., 4., -8., 8., -12., 12.), (-3., -2., -1.5, -1., -.5, 0., 1.),
                   (0., -45., 45., -90., 90., 180.))
    best, clipped = [], []
    for dx, dy, yaw in sorted(grid, key=lambda item: (np.hypot(*item[:2]), abs(item[2]))):
        target = np.eye(4)
        target[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ upright
        target[:2, 3] = home + np.array([dx, dy]) * .001
        target[2, 3] = cell.floor - (hull @ target[2, :3]).min()
        info = {}
        valid = check_payload_path(checker, package, [target], hull, limits, info, independently_check=catalog,
                                   deck_faces_only=True, flat_mesh_witness=witness, deck_plane_uncertainty=True)
        row = dict(dx_mm=dx, dy_mm=dy, axial_yaw_deg=yaw, screen=info, candidate=False)
        trials.append(row)
        if valid:
            support = footprint(body, target, cell.front, cell.floor, .001, gravity_probes)
            margins = support.get("com_margin_m", [])
            row["support"] = support
            if margins and all(m is not None and m >= .002 for m in margins):
                row.update(candidate=True, pose_shelf=target.tolist())
                best.append(dict(row))
        if clipped_probe and not row["candidate"] and "deck margin" in info.get("reason", ""):
            row["clipped_support"] = audit_clipped_support(checker, target, cell, (convex, body),
                                                          gravity_probes, witness)
            if row["clipped_support"]["qualified"]:
                row["pose_shelf"] = target.tolist()
                clipped.append(dict(row))
    return dict(status="upright_placement_candidates_found" if best else "upright_placement_screen_exhausted",
                checks=len(trials), accepted=len(best), nearest=best[:12], trials=trials,
                clipped_support_candidates=len(clipped), clipped_nearest=clipped[:12],
                flat_deck_witness_count=len(confirmed), physical_placement_verified=False, robot_commands=0)


def test_placement_fixture(hold, shelf, target, before, settled, nominal, search, model, out, *, candidate,
                           source_sha256, passive=False, await_quiet=False, planner=None, published=None,
                           passive_reference=None):
    import sapien
    from sapien.physx import PhysxRigidDynamicComponent

    from dataset_station import capture
    from full_shelf_active_view import entity_names
    from full_shelf_contact_release import scene_contacts
    from full_shelf_recovery_probe import matrix

    env = hold.env
    frame = matrix(shelf)
    precondition = None
    if await_quiet:
        import trimesh

        from shared_exit import SharedExitCheck
        from shelf_arm_frames import cell_from_verified_shelf

        inventory = env.actors["products"]
        all_stock = list(inventory.values())
        original = np.stack([matrix(a) for a in all_stock])
        precondition = dict(status="scene_not_quiet", windows=[], peak_background_shift_m=0.,
                            peak_background_rotation_deg=0.)
        if passive_reference is None:
            drift_limits = np.full(len(inventory), .008)
            rotation_limits = np.full(len(inventory), 3.)
        else:
            measured = {r["actor"]: r for r in passive_reference["inventory"]}
            if set(inventory) != set(measured):
                raise ValueError("passive reference and live inventory differ")
            drift_limits = np.array([measured[key]["maximum_passive_drift_m"] + .00015 for key in inventory])
            rotation_limits = np.array([measured[key]["maximum_passive_rotation_deg"] + .15 for key in inventory])
            precondition["passive_reference_sha256"] = passive_reference["sha256"]
        quiet = 0
        for _ in range(24):
            sample = np.stack([matrix(a) for a in all_stock])
            peak = 0.
            for _ in range(12):
                hold.step()
                current = np.stack([matrix(a) for a in all_stock])
                peak = max(peak, float(np.linalg.norm(current[:, :3, 3] - sample[:, :3, 3], axis=1).max()))
                displacement = np.linalg.norm(current[:, :3, 3] - original[:, :3, 3], axis=1)
                rotations = Rotation.from_matrix(current[:, :3, :3] @ original[:, :3, :3].transpose(0, 2, 1)).magnitude()
                precondition["peak_background_shift_m"] = max(precondition["peak_background_shift_m"],
                                                               float(displacement.max()))
                precondition["peak_background_rotation_deg"] = max(precondition["peak_background_rotation_deg"],
                                                                  float(np.rad2deg(rotations.max())))
                exceeded = (displacement > drift_limits) | (rotations > np.deg2rad(rotation_limits))
                if exceeded.any():
                    precondition["background_actor"] = tuple(inventory)[int(np.flatnonzero(exceeded)[0])]
                    return dict(status="fixture_background_layout_unstable", precondition=precondition,
                                independent_fixture_only=True, robot_commands=0)
            quiet = quiet + 1 if peak <= .00020 else 0
            precondition["windows"].append(dict(peak_stock_motion_m=peak, consecutive_quiet=quiet))
            if quiet >= 3:
                precondition["status"] = "stock_quiet_before_fixture"
                break
        if precondition["status"] != "stock_quiet_before_fixture":
            return dict(status="fixture_background_never_quiet", precondition=precondition,
                        independent_fixture_only=True, robot_commands=0)
        cell = cell_from_verified_shelf(published, nominal)
        checker = SharedExitCheck(env, target, frame, planner)
        deck_mesh = trimesh.load(published / "scene/shelf_metal_lateral_gap2.glb", force="scene").to_mesh()
        witness, _ = verified_flat_deck_witness(deck_mesh, cell)
        collision_points = collision_support_points(checker.scene)
        hull = trimesh.Trimesh(vertices=collision_points, faces=ConvexHull(collision_points).simplices, process=False)
        heights = np.c_[np.zeros((5, 2)), np.linspace(.28, .60, 5) * model.z[-1]]
        check = audit_clipped_support(checker, np.asarray(candidate["pose_shelf"]), cell, (hull,), heights, witness)
        precondition["quiet_scene_candidate"] = check
        if not check["qualified"]:
            return dict(status="fixture_candidate_changed_in_settled_scene", precondition=precondition,
                        independent_fixture_only=True, robot_commands=0)
    landing = np.linalg.solve(frame, matrix(target)) if passive else np.asarray(candidate["pose_shelf"])
    placement = frame @ landing
    quaternion = Rotation.from_matrix(placement[:3, :3]).as_quat()[[3, 0, 1, 2]]
    names, deck = entity_names(target), entity_names(shelf)
    others = [(name, a, matrix(a)[:3, 3].copy()) for name, a in env.actors["products"].items() if a is not target]
    rigid = target._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
    if not passive:
        target.set_pose(sapien.Pose(placement[:3, 3], quaternion))
        rigid.set_linear_velocity(np.zeros(3, dtype=np.float32))
        rigid.set_angular_velocity(np.zeros(3, dtype=np.float32))
        rigid.wake_up()
    capture(env.get_obs(), out / "fixture_positioned.npz", include_right_head=True)
    rows, prior = [], env._after_simulation_step
    result = dict(status="fixture_stand_not_verified", independent_fixture_only=True, robot_commands=0,
                  source_sha256=source_sha256, samples=rows, candidate=candidate, passive_control=passive,
                  precondition=precondition)

    def watch():
        prior()
        contacts = [pair for pair in scene_contacts(env) if names.intersection(pair)]
        current = np.linalg.solve(frame, matrix(target))
        tilt = np.rad2deg(np.arccos(np.clip(current[2, 2], -1., 1.)))
        shift = np.linalg.norm(current[:3, 3] - landing[:3, 3])
        stock, neighbor = max((float(np.linalg.norm(matrix(a)[:3, 3] - initial)), name)
                              for name, a, initial in others)
        rows.append(dict(tick=len(rows) + 1, tilt_deg=float(tilt), drift_m=float(shift),
                         neighbor_drift_m=stock, neighbor_name=neighbor,
                         contacts=contacts, center_m=current[:3, 3].tolist()))
        if (not passive and (any(not deck.intersection(pair) for pair in contacts) or tilt > 2. or shift > .0012)
                or stock > .0015):
            raise Rejected("fixture lost isolation, position or upright tolerance")

    try:
        env._after_simulation_step = watch
        for _ in range(48):
            hold.step()
    except Rejected as exc:
        result["reason"] = str(exc)
    finally:
        env._after_simulation_step = prior
        capture(env.get_obs(), out / "fixture_final.npz", include_right_head=True)
    tail = rows[-40:]
    if (not passive and len(rows) >= 240 and len(tail) == 40 and all(r["contacts"] for r in tail)
            and max(r["tilt_deg"] for r in tail) - min(r["tilt_deg"] for r in tail) <= .25
            and np.max(np.linalg.norm(np.asarray([r["center_m"] for r in tail])
                                      - np.asarray(tail[-1]["center_m"]), axis=1)) <= .00035):
        result["status"] = "fixture_stand_verified"
    if passive:
        result["status"] = "passive_window_measured"
    return result
