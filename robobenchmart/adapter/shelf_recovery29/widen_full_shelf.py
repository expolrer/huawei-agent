"""Build and physically validate a lateral-clearance variant of the complete drink shelf."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from dataset_station import STATION, as_array, dataset_reset
from full_shelf_impact_report import CONDITIONS, report_trial, set_camera, shot
from full_shelf_recovery_probe import SOURCE_SHA, checked_catalog, matrix
from probe_disturbance import StationHold
from probe_simulation import gpu_render_cpu_readback, open_scene


LAYOUT = "layout_data_pick_to_basket_1_c018431d_5.json"
GRAPH = "pick_to_basket_1_c018431d_5_mixed_shelf.json"
WIDE_ASSET = "fixtures.shelf_metal_lateral_gap2"
OLD_BAY_XY = (15.639999570846557, 1.3000000000000003)
TOL = .0002


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_document(path, doc):
    path.write_text(json.dumps(doc, ensure_ascii=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def set_gaps(bounds, uniform_gap_m=None):
    bounds = np.asarray(bounds, dtype=float)
    if (bounds.shape != (12, 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError("invalid 12-column lateral bounds")
    gaps = bounds[1:, 0] - bounds[:-1, 1]
    if np.any(gaps <= 0):
        raise ValueError("original columns must have positive clearance")
    desired = 2 * gaps if uniform_gap_m is None else np.full(11, uniform_gap_m)
    if not np.isfinite(desired).all() or np.any(desired <= 0.):
        raise ValueError("lateral clearances must be positive and finite")
    change = desired - gaps
    extra = float(np.sum(change))
    shifts = np.r_[0., np.cumsum(change)] - extra * .5
    return shifts, gaps, desired, extra


def rows_by_lane(placements, level):
    return [[row for row in placements if (row["level"], row["column"]) == (level, col)]
            for col in range(1, 13)]


def lane_bounds(lane):
    return min(row["collision_min_m"][0] for row in lane), max(row["collision_max_m"][0] for row in lane)


def deck_edges(mesh, height):
    triangles = mesh.triangles
    deck = ((np.abs(triangles.mean(axis=1)[:, 2] - height) < .003)
            & (mesh.face_normals[:, 2] > .99) & (mesh.area_faces > .10))
    if np.count_nonzero(deck) < 2:
        raise ValueError("could not isolate the actual horizontal deck faces")
    x = triangles[deck, :, 0]
    return float(x.min()), float(x.max())


def prepare(rbm, scene, original, state, uniform_gap_m=None, spawn_lift_m=0., min_edge_m=None):
    import trimesh
    import yaml

    layout, graph = (json.loads((scene / name).read_text()) for name in (LAYOUT, GRAPH))
    placements = copy.deepcopy(original["placement_records"])
    mesh_file = rbm / "assets" / "shelf_metal.glb"
    mesh = trimesh.load(mesh_file, force="scene")
    deck_mesh = mesh.to_mesh()
    base_width = float(mesh.extents[0])
    if abs(base_width - 1.554) > .005 or abs(float(mesh.bounds[:, 0].mean())) > .001:
        raise ValueError("original metal rack mesh changed")
    shifts = {}
    levels = []
    reserve = 0.
    scale_for_edges = 1.
    for level in (2, 3, 4):
        lanes = rows_by_lane(placements, level)
        if any(len(lane) != 3 for lane in lanes):
            raise ValueError("variant must retain all three depth rows per column")
        boxes = [lane_bounds(lane) for lane in lanes]
        dx, old, desired, extra = set_gaps(boxes, uniform_gap_m)
        reserve = max(reserve, extra, float(np.sum(old)))
        support_z = lanes[0][0]["collision_min_m"][2]
        if min_edge_m is not None:
            left, right = deck_edges(deck_mesh, support_z)
            placed_left, placed_right = boxes[0][0] + dx[0], boxes[-1][1] + dx[-1]
            if not left < 0. < right:
                raise ValueError("deck bounds must straddle the mesh origin")
            # Keep five millimetres of spare clearance for physical settling.
            margin = min_edge_m + .005
            scale_for_edges = max(scale_for_edges, (placed_left - margin) / left,
                                  (placed_right + margin) / right)
        levels.append(dict(level=level, old_gaps_m=old.tolist(), planned_gaps_m=desired.tolist(),
                           lane_x_translation_m=dx.tolist(), deck_height_m=support_z))
        for lane, delta in zip(lanes, dx):
            for row in lane:
                shifts[row["actor"]] = float(delta)
                row["collision_min_m"][0] += float(delta)
                row["collision_max_m"][0] += float(delta)
                row["collision_min_m"][2] += spawn_lift_m
                row["collision_max_m"][2] += spawn_lift_m

    actor_names = {"[ENV#0]_" + node[1] for node in graph["graph"]}
    if len(graph["graph"]) != 108 or actor_names != set(shifts):
        raise ValueError("archive graph actor inventory differs from the manifest")
    for parent, name, spec in graph["graph"]:
        if parent != "world" or set(spec) != {"matrix"}:
            raise ValueError("unexpected product transform representation")
        spec["matrix"][0][3] += shifts["[ENV#0]_" + name]
        spec["matrix"][2][3] += spawn_lift_m
    write_document(scene / GRAPH, graph)

    wanted_width = max(base_width + reserve, base_width * scale_for_edges)
    reserve = wanted_width - base_width
    mesh.apply_transform(np.diag([wanted_width / base_width, 1., 1., 1.]))
    new_mesh = scene / "shelf_metal_lateral_gap2.glb"
    mesh.export(new_mesh)
    config = yaml.safe_load((scene / "input_config.yaml").read_text())
    assets = config["assets"]["fixtures"]
    base_asset = copy.deepcopy(assets["shelf_metal"])
    base_asset["asset_file_path"] = str(new_mesh)
    assets["shelf_metal_lateral_gap2"] = base_asset
    (scene / "input_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    arrangements = layout["layout_data"]
    active, = arrangements["active_shelvings"]
    shelves = arrangements["inactive_shelvings"]
    matching = [bay for bay in shelves if np.allclose([bay["x"], bay["y"]], OLD_BAY_XY, rtol=0., atol=1e-6)
                and bay["asset_name"] == "fixtures.shelf_metal" and bay["orientation"] == "horizontal"]
    if len(matching) != 1 or active["name"] != Path(GRAPH).stem:
        raise ValueError("original bay is not unique")
    original_bay = matching[0]
    active.update(asset_name=WIDE_ASSET, l=wanted_width)
    original_bay.update(asset_name=WIDE_ASSET, l=wanted_width)
    # The loader replaces the matching placeholder. Leave the original target bay center unchanged.
    shifted = []
    for bay in shelves:
        if bay is original_bay or abs(bay["y"] - OLD_BAY_XY[1]) > .001:
            continue
        if bay["orientation"] != "horizontal" or bay["asset_name"] != "fixtures.shelf_metal":
            raise ValueError("unexpected fixture on the resized rack's aisle row")
        delta = np.copysign(reserve / 2., bay["x"] - OLD_BAY_XY[0])
        bay["x"] += float(delta)
        if not base_width / 2. < bay["x"] < layout["size_x"] - base_width / 2.:
            raise ValueError("neighbor rack shift conflicts with the room boundary")
        shifted.append(dict(world_x_m=bay["x"], translation_m=float(delta)))
    write_document(scene / LAYOUT, layout)
    state.update(levels=levels, shifts=shifts, placements=placements, base_width_m=base_width,
                 uniform_gap_m=uniform_gap_m, requested_minimum_edge_m=min_edge_m,
                 spawn_lift_m=spawn_lift_m,
                 new_width_m=wanted_width, adjacent_rack_shift_m=reserve / 2.,
                 neighboring_racks=shifted, source_mesh_sha256=sha(mesh_file), revised_mesh_sha256=sha(new_mesh))


def collision_bounds(actor, shelf):
    vertices = np.asarray(actor.get_collision_meshes(first_only=True).vertices)
    local = (vertices - shelf[:3, 3]) @ shelf[:3, :3]
    return local.min(0), local.max(0)


def run(assets, calibration, out, uniform_gap_m=None, run_side_tip=True, spawn_lift_m=0., min_edge_m=None):
    expected, front, profiles = checked_catalog(assets, calibration)
    original = json.loads((assets / "shelf" / "manifest.json").read_text())
    state = {}
    with gpu_render_cpu_readback(), open_scene(
            assets, None, out, "cuda:0", complete_shelf=True,
            prepare_scene=lambda rbm, scene: prepare(rbm, scene, original, state, uniform_gap_m,
                                                      spawn_lift_m, min_edge_m)) as (env, _):
        b = env.unwrapped
        products = b.actors["products"]
        if set(products) != expected:
            raise ValueError("simulator lost or added products")
        shelves = b.actors["fixtures"]["shelves"]
        shelf = shelves[b.active_shelves[0][0]]
        pose = matrix(shelf)
        if np.linalg.norm(pose[:2, 3] - OLD_BAY_XY) > .001:
            raise ValueError("widened bay is not in the original position")
        lo, hi = collision_bounds(shelf, pose)
        if abs((hi - lo)[0] - state["new_width_m"]) > .005:
            raise ValueError("stock arrangement loaded without the widened collision rack")
        row_racks = [actor for actor in shelves.values()
                     if abs(matrix(actor)[1, 3] - pose[1, 3]) < .001]
        spans = sorted((float(matrix(actor)[0, 3] - (
                        state["new_width_m"] if actor is shelf else state["base_width_m"]) / 2.),
                        float(matrix(actor)[0, 3] + (
                        state["new_width_m"] if actor is shelf else state["base_width_m"]) / 2.))
                       for actor in row_racks)
        aisle_gaps = [second[0] - first[1] for first, second in zip(spans, spans[1:])]
        if min(aisle_gaps) < -.001:
            raise ValueError("widened bay overlaps another rack")

        for row in state["placements"]:
            minimum, maximum = collision_bounds(products[row["actor"]], pose)
            if (np.max(np.abs(minimum - row["collision_min_m"])) > TOL
                    or np.max(np.abs(maximum - row["collision_max_m"])) > TOL):
                raise ValueError(f"unexpected depth, height, width or pose change: {row['actor']}")
            if minimum[0] < lo[0] or maximum[0] > hi[0]:
                raise ValueError("product overhangs the widened rack")
            row.update(collision_min_m=minimum.tolist(), collision_max_m=maximum.tolist())
        for level in state["levels"]:
            lanes = rows_by_lane(state["placements"], level["level"])
            bounds = np.array([lane_bounds(lane) for lane in lanes])
            actual = bounds[1:, 0] - bounds[:-1, 1]
            error = float(np.max(np.abs(actual - level["planned_gaps_m"])))
            if error > TOL:
                raise ValueError("collision geometry does not have the requested lateral clearance")
            level.update(measured_gaps_m=actual.tolist(), maximum_gap_error_m=error)

        def shifted_station(key, observation_standoff=0.):
            record = next(record for record, name in front if name == key)
            profile = copy.deepcopy(profiles[key])
            profile["base_world_xyz"] = (np.asarray(profile["base_world_xyz"])
                                         + pose[:3, 0] * state["shifts"][record["actor"]]
                                         - pose[:3, 1] * observation_standoff).tolist()
            dataset_reset(env, profile)
            return StationHold(env), record["actor"]

        initial_scene = b.get_state_dict()
        limits = [(joint, as_array(joint.get_limits()).copy()) for joint in b.agent.robot.get_active_joints()
                  if joint.name in STATION]
        # An empty-space inspection position avoids disturbing stock while checking rack support.
        hold, _ = shifted_station("GenericRedWineBottle", observation_standoff=.18)
        initial = {name: matrix(actor)[:3, 3] for name, actor in products.items()}
        per_actor = {name: 0. for name in products}
        contacts = {}
        names = {getattr(entity, "entity", entity).name: name for name, actor in products.items()
                 for entity in actor._objs}
        for _ in range(60):
            hold.step()
            for name, actor in products.items():
                per_actor[name] = max(per_actor[name], float(np.linalg.norm(
                    matrix(actor)[:3, 3] - initial[name])))
            for contact in b.scene.get_contacts():
                a, c = (getattr(body, "entity", body).name for body in contact.bodies)
                impulse = max((float(np.linalg.norm(p.impulse)) for p in contact.points), default=0.)
                if impulse < 1e-5:
                    continue
                for who, other in ((a, c), (c, a)):
                    if who in names:
                        relevant = contacts.setdefault(names[who], {})
                        relevant[other] = max(relevant.get(other, 0.), impulse)
        largest = max(per_actor.values())
        if largest > .005:
            unstable = [
                dict(actor=name, max_motion_m=drift, start_world_m=initial[name].tolist(),
                     end_world_m=matrix(products[name])[:3, 3].tolist(),
                     contacts=contacts.get(name, {}))
                for name, drift in sorted(per_actor.items(), key=lambda item: -item[1]) if drift > .005
            ]
            write_document(out / "settling_failed.json", dict(unstable=unstable, station=hold.report()))
            print("UNSTABLE", json.dumps(unstable[:6]), flush=True)
            raise ValueError(f"widened rack stock unstable: {largest:.6f} m")
        expected_deck = {row["actor"]: row["collision_min_m"][2] for row in original["placement_records"]}
        height_error = max(abs(collision_bounds(actor, pose)[0][2] - expected_deck[name])
                           for name, actor in products.items())
        if height_error > .004:
            raise ValueError(f"settled products do not match original shelf heights: {height_error:.6f} m")
        if min_edge_m is not None:
            physical_mesh = shelf.get_collision_meshes(first_only=True).copy()
            physical_mesh.apply_transform(np.linalg.inv(pose))
            for level in state["levels"]:
                lanes = rows_by_lane(state["placements"], level["level"])
                left, right = deck_edges(physical_mesh, level["deck_height_m"])
                first = min(collision_bounds(products[row["actor"]], pose)[0][0] for row in lanes[0])
                last = max(collision_bounds(products[row["actor"]], pose)[1][0] for row in lanes[-1])
                measured = [float(first - left), float(right - last)]
                if min(measured) < min_edge_m:
                    raise ValueError(f"outer lane does not meet the actual deck clearance: {measured}")
                level.update(physical_deck_edges_m=[left, right], settled_edge_clearances_m=measured)
        camera = b.scene.sub_scenes[0].add_camera("validated_full_rack", 1680, 1120, .64, .02, 15.)
        photo = "full_shelf_gap2.jpg" if uniform_gap_m is None else "full_shelf_equal_gap.jpg"
        set_camera(camera, pose, [1.15, -2.83, 1.71], [0., 0., 1.04])
        if not cv2.imwrite(str(out / photo), shot(b, camera), [cv2.IMWRITE_JPEG_QUALITY, 85]):
            raise IOError("could not write the validated rack preview")
        manifest = dict(original, status="lateral_clearance_verified", scene_dir=str(out / "scene"),
                        source_sha256=SOURCE_SHA, width_m=state["new_width_m"], levels=[2, 3, 4],
                        placement_records=state["placements"], grasp_replays_performed=0,
                        max_settling_motion_m=largest, layout_unchanged=False,
                        fanta_level3_column3_x_unchanged=False,
                        uniform_lateral_clearance_m=uniform_gap_m,
                        minimum_lateral_deck_edge_clearance_m=min_edge_m,
                        simulation_spawn_lift_m=spawn_lift_m,
                        min_intercolumn_clearance_m=min(min(row["measured_gaps_m"]) for row in state["levels"]))
        write_document(out / "manifest.json", manifest)
        receipt = {key: value for key, value in state.items() if key not in ("shifts", "placements")}
        receipt.update(verified_actors=len(products), minimum_rack_gap_m=min(aisle_gaps),
                       maximum_stock_shift_m=largest, physics_steps=hold.samples, station=hold.report(),
                       validation_camera_standoff_m=.18, max_settled_deck_height_error_m=height_error)
        write_document(out / "gap2_validation.json", receipt)
        print(json.dumps({key: value for key, value in receipt.items() if key != "neighboring_racks"}), flush=True)
        if not run_side_tip:
            return
        for joint, original_limits in limits:
            joint.set_limits(original_limits)
        b.set_state_dict(initial_scene)
        case, sku, linear, angular = next(row for row in CONDITIONS if row[0] == "cola_toward_next_lane")
        hold, actor_name = shifted_station(sku)
        for _ in range(24):
            hold.step()
        slots = {r["actor"]: (r["level"], r["column"], r["row"]) for r in state["placements"]}
        result = report_trial(hold, actor_name, products, slots, pose, linear, angular)
        result.update(case=case, linear_shelf_m_s=linear, angular_shelf_rad_s=angular,
                      measured_steps_after_bump=80)
        write_document(out / "gap2_side_tip.json", result)
        print("SIDE_TIP", json.dumps({k: v for k, v in result.items() if k != "all_products"}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--uniform-gap-mm", type=float)
    p.add_argument("--spawn-lift-mm", type=float, choices=(0., 1., 2.), default=0.)
    p.add_argument("--edge-clearance-mm", type=float)
    p.add_argument("--skip-side-tip", action="store_true")
    a = p.parse_args()
    clearance = None if a.uniform_gap_mm is None else a.uniform_gap_mm * .001
    edge = None if a.edge_clearance_mm is None else a.edge_clearance_mm * .001
    if edge is not None and (clearance is None or not np.isfinite(edge) or edge < clearance):
        p.error("side clearance must be finite and at least the uniform column clearance")
    run(a.assets.resolve(strict=True), a.calibration.resolve(strict=True), a.out.resolve(),
        clearance, not a.skip_side_tip, a.spawn_lift_mm * .001, edge)
