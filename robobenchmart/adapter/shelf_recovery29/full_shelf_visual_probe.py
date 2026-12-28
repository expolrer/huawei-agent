"""Observe a bumped front item on the full shelf; ground truth is for scoring only."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from dataset_station import CAMERAS, STATION, as_array, capture, dataset_reset
from full_shelf_recovery_probe import PREVIEWS, SOURCE_SHA, checked_catalog, matrix
from neighbor_impact import NeighborImpact
from probe_disturbance import StationHold
from probe_simulation import gpu_render_cpu_readback, open_scene
from recovery import Rejected, color_ranked_component, color_signature, foreground, register


VIEWS = dict(CAMERAS, right_head="right_base_camera_link")
IMPULSES = {"nudge": (-.035, 2.5), "tip": (-.10, 6.)}
SAMPLE_TICKS = (5, 10, 20, 40, 60, 80)

NATIVE_PACKAGES = {
    "DuffBeerCan":"duff_can_rotated.glb",
    "MonsterEnergyDrink":"monster_energy_drink_rotated.glb",
    "LitEnergyDrinkClassic":"lit_energy_-_energy_drink_by_mikhail_litvin_rotated.glb",
    "FantaSaborNaranja2L":"fanta_naranja_2l_rotated.glb",
}


def package_asset(assets, sku):
    if not sku.isascii() or not sku.isalnum():
        raise ValueError("invalid package SKU")
    if sku in NATIVE_PACKAGES:
        return assets/"RoboBenchMart"/"assets"/"preprocessed"/NATIVE_PACKAGES[sku]
    return assets/"shelf"/"scene"/"bottles"/(sku+".glb")


def sensor_views(obs, shelf_from_world):
    views = {}
    for key, name in VIEWS.items():
        data, camera = obs["sensor_data"][name], obs["sensor_param"][name]
        transform = (shelf_from_world @ as_array(camera["cam2world_gl"])[0]
                     @ np.diag([1., -1., -1., 1.]))
        k = np.array(as_array(camera["intrinsic_cv"])[0], dtype=float)
        k[:2, 2] -= .5
        views[key] = (as_array(data["depth"])[0, ..., 0].copy() * .001,
                      as_array(data["rgb"])[0].copy(), k, transform)
    return views


def nominal_and_search_boxes(record, front):
    lo = np.array(record["collision_min_m"])
    hi = np.array(record["collision_max_m"])
    height = hi[2] - lo[2]
    nominal = np.array([lo - .004, hi + .004])
    search = np.array([lo - [.035, 1.25 * height, .026], hi + [.035, .025, .025]])
    for other, _ in front:
        if other["level"] != record["level"]:
            continue
        step = other["column"] - record["column"]
        if step == -1:
            search[0, 0] = (other["collision_max_m"][0] + lo[0]) * .5
        elif step == 1:
            search[1, 0] = (other["collision_min_m"][0] + hi[0]) * .5
    return nominal, search


def fixed_view_pairs(before, after):
    stable, excluded = {}, {}
    for key, (_, _, k, pose) in after.items():
        _, _, old_k, old_pose = before[key]
        drift = dict(translation_m=float(np.linalg.norm(old_pose[:3, 3] - pose[:3, 3])),
                     rotation_deg=float(np.rad2deg(Rotation.from_matrix(
                         old_pose[:3, :3].T @ pose[:3, :3]).magnitude())))
        if (not np.allclose(old_k, k, rtol=0., atol=1e-5) or drift["translation_m"] > .0002
                or drift["rotation_deg"] > .02):
            excluded[key] = drift
        else:
            stable[key] = after[key]
    return {key: before[key] for key in stable}, stable, excluded


def points_and_pixels(views, box, previous=None):
    points, colors, pixels = [], [], []
    for key, (depth, rgb, k, pose) in views.items():
        if previous is None:
            background = np.full(depth.shape, depth.max() + .5)
        else:
            background = previous[key][0]
        cloud, (y, x) = foreground(depth, background, k, pose, box, with_pixels=True)
        if len(cloud):
            points.append(cloud)
            colors.append(rgb[y, x])
            pixels.extend(zip([key] * len(y), y.tolist(), x.tolist()))
    if not points:
        raise Rejected("no supported depth in the target lane")
    return np.concatenate(points), np.concatenate(colors), pixels


def detect(before, after, nominal, search, catalog_profile=None, *, priority_box=None):
    """Return identifiers of measured candidate pixels, not simulator actor IDs."""
    before, after, excluded = fixed_view_pairs(before, after)
    views = dict(compared_views=list(after), excluded_views=excluded)
    if not after:
        return dict(status="no_fixed_camera", **views), [], None
    try:
        ref, rgb, _ = points_and_pixels(before, nominal)
        source, colors, pixels = points_and_pixels(after, search, previous=before)
        if priority_box is not None:
            # Widening the search must not evict original pixels during voxel sampling.
            inside=np.all((source>=priority_box[0]) & (source<=priority_box[1]),axis=1)
            order=sorted(range(len(pixels)),key=lambda i:(not inside[i],pixels[i]))
            source,colors=source[order],colors[order]
            pixels=[pixels[i] for i in order]
        picked, candidates = color_ranked_component(source, colors, color_signature(rgb))
    except Rejected as exc:
        return dict(status="not_observed", reason=str(exc), **views), [], None
    if picked is None:
        return dict(status="no_unique_color_component", candidates=candidates, **views), [], None
    _, nearest = cKDTree(source).query(picked)
    selected = [pixels[i] for i in nearest]
    evidence = dict(status="candidate_observed", reference_points=len(ref), selected_points=len(picked),
                    candidates=candidates, center_shelf_m=np.median(picked, axis=0).tolist(), **views)
    try:
        r, t, metrics = register(ref, picked)
        evidence["registration"] = dict(metrics, rotation=r.tolist(), translation_m=t.tolist())
    except Rejected as exc:
        evidence["geometry_rejection"] = str(exc)
    if catalog_profile is not None:
        from radial_pose import DepthView, estimate

        depth_views = [DepthView.measured(depth, k, np.linalg.inv(transform))
                       for depth, _, k, transform in after.values()]
        origins = [transform[:3, 3] for _, _, _, transform in after.values()]
        try:
            _, _, evidence["catalog_pose"] = estimate(picked, catalog_profile, origins, views=depth_views)
        except Rejected as exc:
            evidence["catalog_pose_rejection"] = str(exc)
    return evidence, selected, picked


def score_pixels(obs, selected, actor_id):
    # This runs after detection; no segmentation image or ID enters detect().
    exact, visible, count = 0, 0, {}
    chosen = {}
    for key, y, x in selected:
        chosen.setdefault(key, set()).add((y, x))
    for key, name in VIEWS.items():
        stream = obs["sensor_data"][name]
        image = as_array(stream["segmentation"])[0, ..., 0]
        valid = as_array(stream["depth"])[0, ..., 0] > 80
        measured = (image == actor_id) & valid
        visible += int(measured.sum())
        for y, x in chosen.get(key, ()):
            signature = int(image[y, x])
            count[signature] = count.get(signature, 0) + 1
            exact += int(measured[y, x])
    return dict(true_target_pixels=exact, all_visible_target_pixels=visible,
                purity=exact / len(selected) if selected else None,
                visible_target_recall=exact / visible if visible else None, selected_scene_id_counts=count)


def front_rest_check(before, current, nominal, model):
    """A stationary-looking front row may justify inaction, never a new grasp."""
    from short_bottle_upright_audit import compare_upright
    fit = compare_upright(before, current, nominal, model)
    if fit["status"] == "upright_geometry_consistent":
        usable = [row for row in fit["views"].values() if "post" in row]
        if len(usable) >= 2 and all(row["absolute_tilt_deg"] <= 1. and
                                   np.linalg.norm(row["origin_delta_m"]) <= .002 for row in usable):
            return dict(status="front_upright_no_action", evidence=fit)
    return dict(status="front_identity_unresolved", evidence=fit)


def front_track_veto(observations, nominal):
    """Reject a broken target track. Passing this check does not establish identity."""
    missing = longest = 0
    reasons = []
    for center in observations:
        if center is None or np.shape(center) != (3,) or not np.isfinite(center).all():
            missing += 1
            longest = max(longest, missing)
        else:
            missing = 0
    if longest >= 2:
        reasons.append("track_interrupted")
    if not observations or missing:
        reasons.append("missing_final_observation")
    elif observations[-1][1] > nominal[1,1]:
        reasons.append("origin_behind_front_row")
    return dict(reasons=reasons, longest_missing=longest, rear_limit_m=float(nominal[1,1]))


def trial(env, shelf, products, record, key, profile, front, impulse, out, catalog_profile=None,
          scan=None, audit_start=None, warmup_steps=20, disturbance=None):
    import sapien

    target = products[record["actor"]]
    out.mkdir()
    station = dataset_reset(env, profile)
    hold = StationHold(env)
    fixture=getattr(disturbance,"fixture_index",None)
    if fixture is not None:
        from multi_pose_survey import FIXTURES
        dx=FIXTURES[fixture][0]*.001
        if len(products)!=108 or warmup_steps!=60 or dx!=disturbance.dx_m:
            raise Rejected("incorrect passive fixture")
        initial=target.pose.sp
        if dx:
            shift=matrix(shelf)[:3,0]*dx
            target.set_pose(sapien.Pose(p=initial.p+shift,q=initial.q))
    import os
    can_idle = os.environ.get("CAN_UPRIGHT_DECK_AUDIT")=="1"
    edge_probe=os.environ.get("CAN_EDGE_PROBE")=="1"
    if edge_probe:
        if key!="WheatBeerCan" or not getattr(disturbance,"rear_gap3",False) or len(products)!=108:
            raise Rejected("edge probe only for full WheatBeerCan fixture")
        bodies=[target._objs[0].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent),
                shelf._objs[0].find_component_by_type(sapien.physx.PhysxRigidStaticComponent)]
        shapes=[b.collision_shapes[0] for b in bodies if b is not None and len(b.collision_shapes)==1]
        if len(shapes)!=2 or any(abs(s.contact_offset-.02)>1e-7 or s.rest_offset!=0 for s in shapes):
            raise Rejected("unexpected edge probe geometry")
        for shape in shapes:
            shape.set_contact_offset(.001)
            if abs(shape.contact_offset-.001)>1e-7 or shape.rest_offset!=0:
                raise Rejected("edge probe offset readback failed")
        (out/"contact_probe.json").write_text(json.dumps(dict(contact_m=[s.contact_offset for s in shapes],
            rest_m=[s.rest_offset for s in shapes],diagnostic_only=True)))
    if can_idle and os.environ.get("CAN_SHAPE_AUDIT")=="1":
        neighbors={n:matrix(a).copy() for n,a in products.items() if a is not target}
        neighbor_peak=[0.,0.]
        motion=np.zeros((len(neighbors),2))
    if can_idle or os.environ.get("YOGURT_STATIC_DECK_AUDIT")=="1":
        from full_shelf_active_view import entity_names
        allowed = ("WheatBeerCan","ColaZeroCan") if can_idle else ("YogurtDrinkBottle",)
        if key not in allowed or len(products)!=108 or not getattr(disturbance,"rear_gap3",False):
            raise Rejected("requires independent full gap3 fixture")
        body = target._objs[0].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        names, deck = entity_names(target),entity_names(shelf)
        previous = hold.env._after_simulation_step
        rows = []
        def sample(*args,**kwargs):
            previous(*args,**kwargs)
            points = []
            other = []
            for pair in hold.env.scene.get_contacts():
                ids = {getattr(b,"entity",b).name for b in pair.bodies}
                if ids & names and ids & deck:
                    points.extend(float(np.linalg.norm(p.impulse)) for p in pair.points)
                elif can_idle and ids & names and any(np.linalg.norm(p.impulse)>1e-5 for p in pair.points):
                    other.append(sorted(ids))
            rows.append(dict(max_ns=max(points,default=0.),points=len(points),
                             vz=float(body.linear_velocity[2]),z=float(matrix(target)[2,3]),
                             upright=float(matrix(target)[2,2])))
            if can_idle:
                sleeping = body.is_sleeping
                rows[-1].update(impulses_ns=points,other_contacts=other,
                                sleeping=bool(sleeping() if callable(sleeping) else sleeping))
        hold.env._after_simulation_step = sample
        try:
            for _ in range(100):
                hold.step()
                if can_idle and os.environ.get("CAN_SHAPE_AUDIT")=="1":
                    poses=np.stack([matrix(products[n]) for n in neighbors])
                    ref=np.stack(list(neighbors.values()))
                    neighbor_peak[0]=max(neighbor_peak[0],float(np.linalg.norm(poses[:,:3,3]-ref[:,:3,3],axis=1).max()))
                    neighbor_peak[1]=max(neighbor_peak[1],float(np.degrees(np.arccos(np.clip(poses[:,2,2],-1,1))).max()))
                    motion[:,0]=np.maximum(motion[:,0],np.linalg.norm(poses[:,:3,3]-ref[:,:3,3],axis=1))
                    motion[:,1]=np.maximum(motion[:,1],np.degrees(np.arccos(np.clip(poses[:,2,2],-1,1))))
        finally:
            hold.env._after_simulation_step = previous
        report = dict(station=station,actor=record["actor"],mass=float(body.mass),
                      sim_hz=float(hold.env.sim_freq),rows=rows)
        if can_idle:
            report.update(case=key,gravity_z=float(hold.env.scene.px.get_config().gravity[2]),
                          protocol="upright_stand_no_disturbance_no_grasp")
            if os.environ.get("CAN_SHAPE_AUDIT")=="1":
                report.update(edge_probe=edge_probe,neighbor_peak_m_deg=neighbor_peak,
                              peak_by_actor=dict(zip(neighbors,motion.tolist())))
        elif os.environ.get("YOGURT_COMPARE_SUPPORT")=="1":
            from cola_support_shape_clone import compare_idle_support
            nominal, _ = nominal_and_search_boxes(record,front)
            report["isolated"] = compare_idle_support(hold.env,shelf,target,nominal)
        if os.environ.get("CAN_SHAPE_AUDIT")=="1":
            from sapien.physx import PhysxRigidStaticComponent, PhysxRigidDynamicComponent
            def describe(actor):
                entity=actor._objs[0]
                component=entity.find_component_by_type(PhysxRigidStaticComponent)
                if component is None:
                    component=entity.find_component_by_type(PhysxRigidDynamicComponent)
                return [dict(kind=type(s).__name__,rest_m=float(s.rest_offset),
                             contact_m=float(s.contact_offset),pose=s.local_pose.to_transformation_matrix().tolist(),
                             half=np.asarray(getattr(s,"half_size",[])).tolist())
                        for s in component.collision_shapes]
            report["shape_audit"]=dict(target=describe(target),shelf=describe(shelf))
        (out.parent/"deck_idle.json").write_text(json.dumps(report,allow_nan=False))
        raise SystemExit(0)
    quiet = getattr(disturbance, "verify_quiet_stock", False)
    if quiet:
        if len(products) != 108 or key != "BlackCoffeeCan":
            raise Rejected("quiet comparison requires the full coffee fixture")
        warmup_steps = 300
        stock = []
    observer = getattr(disturbance, "stock_observer", None)
    if observer:
        observer(hold, shelf, -warmup_steps)
    for warm_tick in range(warmup_steps):
        hold.step()
        if quiet and warm_tick >= warmup_steps-41:
            stock.append(np.stack([matrix(actor) for actor in products.values()]))
        if observer:
            observer(hold, shelf, warm_tick+1-warmup_steps)
    if quiet:
        stock = np.asarray(stock)
        shift = np.linalg.norm(stock[:,:,:3,3]-stock[0,:,:3,3], axis=2)
        rotation = np.linalg.norm(stock[:,:,:3,:3]-stock[0,:,:3,:3], axis=(2,3))
        quiet_report = dict(count=len(products), steps=warmup_steps, window=40,
                            max_shift_m=float(shift.max()), max_rotation_rad=float(
                                2*np.arcsin(np.clip(rotation.max()/np.sqrt(8),0.,1.))),
                            minimum_upright_cosine=float(stock[:,:,2,2].min()))
        (out/"stock_quiet.json").write_text(json.dumps(quiet_report, allow_nan=False))
        if not (quiet_report["max_shift_m"] <= .0001 and quiet_report["max_rotation_rad"] <= np.deg2rad(.1)
                and quiet_report["minimum_upright_cosine"] >= np.cos(np.deg2rad(1.))):
            raise Rejected("stock still moving before impact")
    shelf_world = matrix(shelf)
    shelf_inverse = np.linalg.inv(shelf_world)
    nominal, search = nominal_and_search_boxes(record, front)
    import os
    if os.environ.get("RECOVERY_CONTINUOUS_HD") == "1" and key == "YogurtDrinkBottle":
        from rear_hd_record import RecoveryReview
        if hold.recorder is not None or os.environ.get("RECOVERY_SIDE_HD") == "1":
            raise ValueError("a recording hook is already active")
        hold.recorder = RecoveryReview(hold, out, shelf_world, nominal)
    first_pose = shelf_inverse @ matrix(target)
    if first_pose[2, 2] < np.cos(np.deg2rad(8.)):
        raise Rejected("first item not upright before the test impulse")
    before_obs = hold.env.get_obs()
    before = sensor_views(before_obs, shelf_inverse)
    start_audit = audit_start(hold.env) if audit_start is not None else None
    capture(before_obs, out / "upright.npz", include_right_head=True)
    actor_id = int(as_array(target.per_scene_id).reshape(-1)[0])
    reference, _, pixels = points_and_pixels(before, nominal)
    baseline_audit = score_pixels(before_obs, pixels, actor_id)
    if len(reference) < 30:
        raise Rejected("too few measured points in the upright reference")
    rigid = target._objs[0].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    if rigid is None or rigid.kinematic:
        raise RuntimeError("target is not a dynamic PhysX actor")
    speed, roll = IMPULSES[impulse]
    impact = NeighborImpact(env, target)
    samples = []
    early_audit=[]
    imposed = []
    with impact.during_disturbance():
        if disturbance is None:
            rigid.linear_velocity = (shelf_world[:3, :3] @ [0., speed, 0.]).astype(np.float32)
            rigid.angular_velocity = (shelf_world[:3, :3] @ [roll, 0., 0.]).astype(np.float32)
        sample_ticks = SAMPLE_TICKS + ((100,) if getattr(disturbance,"rear_gap3",False) else ())
        for tick in range(1, sample_ticks[-1] + 1):
            if disturbance is not None:
                impact_box=nominal if fixture is None else nominal+[disturbance.dx_m,0.,0.]
                event = disturbance(rigid, shelf_world, impact_box, tick)
                if event is not None:
                    imposed.append(event)
            hold.step()
            if observer:
                observer(hold, shelf, tick)
            if getattr(disturbance,"rear_gap3",False) and tick in (1,2,3,4):
                if fixture is not None:
                    early_audit.append((shelf_inverse @ matrix(target)).tolist())
                capture(hold.env.get_obs(),out/f"early_{tick:03}.npz",include_right_head=True)
            if tick in sample_ticks:
                samples.append((tick, hold.env.get_obs(), shelf_inverse @ matrix(target)))
    result = dict(case=key, impulse=impulse, slot=[record["level"], record["column"], 1],
                  nominal_box_shelf_m=nominal.tolist(), search_box_shelf_m=search.tolist(),
                  station=station, hold=hold.report(), baseline_audit=baseline_audit,
                  shelf_from_world=shelf_inverse.tolist(),
                  neighbor_audit=impact.receipt(), samples=[])
    if disturbance is not None:
        result["imposed_disturbance"] = imposed
    if fixture is not None:
        result["fixture_audit_only"]=dict(index=fixture,dx_m=disturbance.dx_m,
                upright=first_pose.tolist(),settled=samples[-1][2].tolist(),early=early_audit)
    result["disturbance_source"] = ("velocity_override" if disturbance is None else
                                    "centered_rest_fixture" if len(imposed)==1 and imposed[0].get("fixture")=="centered_rest_only" else
                                    "stationary_preview" if getattr(disturbance,"stationary_preview",False) and not imposed else
                                    "external_impulse" if any("impulse_shelf_ns" in e for e in imposed)
                                    else "unverified")
    tracked = []
    for tick, obs, pose in samples:
        capture(obs, out / f"disturbed_{tick:03}.npz", include_right_head=True)
        try:
            row, selected, _ = detect(before, sensor_views(obs, shelf_inverse), nominal, search, catalog_profile)
        except Rejected as exc:
            row, selected = dict(status="not_observed", reason=str(exc)), []
        tracked.append((row.get("catalog_pose") or {}).get("origin_m"))
        sc = score_pixels(obs, selected, actor_id)
        row.update(tick=tick, audit=sc, target_root_shelf_m=pose[:3, 3].tolist(),
                   target_translation_from_start_m=float(np.linalg.norm(pose[:3, 3] - first_pose[:3, 3])),
                   tilt_deg=float(np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.)))))
        fit = row.get("registration")
        if fit:
            actual = pose @ np.linalg.inv(first_pose)
            error = Rotation.from_matrix(np.asarray(fit["rotation"]).T @ actual[:3, :3])
            row["registration_audit"] = dict(rotation_error_deg=float(np.rad2deg(error.magnitude())),
                                             origin_error_m=float(np.linalg.norm(
                                                 np.asarray(fit["rotation"]) @ first_pose[:3, 3]
                                                 + fit["translation_m"] - pose[:3, 3])))
        if "catalog_pose" in row:
            predicted = np.array(row["catalog_pose"]["upright"])
            row["catalog_axis_audit_deg"] = float(np.rad2deg(np.arccos(np.clip(predicted @ pose[:3, 2], -1., 1.))))
        result["samples"].append(row)
    if scan is not None and key == "FantaSaborNaranja2L":
        veto = result["front_track"] = front_track_veto(tracked, nominal)
        if veto["reasons"]:
            rest = front_rest_check(before, sensor_views(samples[-1][1], shelf_inverse), nominal, catalog_profile)
            result["active_view"] = dict(**rest, veto=veto, approach_commands=0, closure_commands=0)
            scan = None
    if scan is not None:
        if start_audit is not None:
            result["observation_start_audit_before_bump"] = start_audit
        result["active_view"] = scan(hold, shelf, target, before, samples[-1][1], nominal,
                                     search, catalog_profile, out)
        probe = result["active_view"].get("empty_trial",{}).get("touch")
        if probe is not None:
            result["disturbance_source"] = ("arm_touch_probe" if probe.get("loaded") else "arm_touch_unverified")
    (out / "visual_trial.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def run(assets, calibration, out, backend, selected_case=None, use_catalog=False,
        selected_impulse=None, scan=None, audit_start=None, published_shelf=None, aligned_stations=None,
        disturbance=None, sim_config=None, catalog_mesh=None):
    expected, front, profiles = checked_catalog(assets, calibration)
    if catalog_mesh is not None and (selected_case not in PREVIEWS or not use_catalog):
        raise ValueError("catalog mesh override requires one named case with catalog fitting enabled")
    variant = None
    if published_shelf is not None:
        from verified_shelf_variant import VerifiedShelf

        variant = VerifiedShelf(published_shelf, front)
        front = variant.front
    aligned, robot_variant = None, None
    if aligned_stations is not None:
        from full_shelf_aligned_station import configure_lift
        from full_shelf_recovery_probe import checked
        from verified_shelf_variant import SHA

        if variant is None:
            raise ValueError("aligned stations require their validated shelf release")
        file, digest = aligned_stations
        receipt = json.loads(checked(file, digest))
        if (receipt["shelf_sha256"] != SHA["manifest.json"] or Path(receipt["source_shelf"]) != variant.root
                or receipt["verified"] != 36 or receipt["rejected"]
                or receipt["simulator_lift_range_m"] != [0., .90]):
            raise ValueError("invalid or mismatched aligned station evidence")
        aligned = {row["case"]: row["profile"] for row in receipt["poses"] if row["status"] == "aligned"}
        if aligned.keys() != profiles.keys() or len(receipt["poses"]) != len(aligned):
            raise ValueError("aligned station scope must match the archive")
        for key, profile in aligned.items():
            archive = profiles[key]
            if any(profile[f] != archive[f] for f in ("trace_sha256", "measured_arm_rad", "measured_jaw_m")):
                raise ValueError("aligned station changed dataset arm or jaw pose")
        robot_variant = configure_lift
    stage_scene = None if variant is None else variant.stage
    flat_receipt = {}
    if getattr(disturbance,"flat_diagnostic",False):
        def stage_scene(rbm,scene):
            from bottle_base_probe import flat_variant
            variant.stage(rbm,scene)
            flat_receipt.update(flat_variant(scene))
    with gpu_render_cpu_readback(), open_scene(
            assets, None, out, backend, complete_shelf=True, obs_mode="rgb+depth+segmentation",
            prepare_scene=stage_scene, prepare_robot=robot_variant,
            **({} if sim_config is None else {"sim_config": sim_config})) as (env, _):
        base = env.unwrapped
        products = base.actors["products"]
        if set(products) != expected:
            raise ValueError("visual test requires the unchanged 108-actor shelf")
        shelf = base.actors["fixtures"]["shelves"][base.active_shelves[0][0]]
        gap_report = None
        if getattr(disturbance,"rear_gap3",False):
            from shelf_base_repair import prepare_rear_gap
            gap_report = prepare_rear_gap(shelf, products, variant.root/"scene/shelf_metal_lateral_gap2.glb")
            (out/"row_gap3.json").write_text(json.dumps(gap_report,indent=1,allow_nan=False))
        initial = base.get_state_dict()
        stock = {name: matrix(actor) for name, actor in products.items()}
        limits = [(j, as_array(j.get_limits()).copy()) for j in base.agent.robot.get_active_joints()
                  if j.name in STATION]
        result = dict(source_sha256=SOURCE_SHA, loaded_product_actors=len(products),
                      active_view_requested=scan is not None,
                      tracking_inputs=["RGB", "depth", "camera calibration", "nominal slot"],
                      offline_truth_only=True, trials=[])
        if flat_receipt:
            from bottle_base_probe import inventory
            result["flat_diagnostic"]=dict(flat_receipt,actual=[row for row in inventory(env)
                                              if "YogurtDrinkBottle" in row["name"]])
            if len(result["flat_diagnostic"]["actual"])!=3 or any(
                    r["bottom_tilt_deg"]>.01 for r in result["flat_diagnostic"]["actual"]):
                raise ValueError("flat diagnostic not applied to exactly three bottles")
        if sim_config is not None:
            result["diagnostic_clock"] = dict(sim_hz=base.sim_freq, control_hz=base.control_freq)
        if variant is not None:
            result["published_shelf"] = str(variant.root)
            if gap_report:
                result["row_gap3"] = gap_report
            result["lateral_station_recalibration_m"] = variant.dx
        if aligned_stations is not None:
            result["aligned_stations_sha256"] = aligned_stations[1]
        for record, key in front:
            if key not in PREVIEWS or (selected_case is not None and key != selected_case):
                continue
            catalog_profile = None
            if use_catalog:
                from radial_pose import RadialProfile

                asset = catalog_mesh if catalog_mesh is not None else package_asset(assets,record["sku"])
                catalog_profile = RadialProfile.from_glb(asset)
                nominal_height = record["collision_max_m"][2] - record["collision_min_m"][2]
                if abs(catalog_profile.z[-1] - nominal_height) > .006:
                    raise Rejected(f"catalog and shelf disagree on package scale for {key}")
                result["catalog_source"] = dict(case=key, path=str(asset), height_m=float(catalog_profile.z[-1]))
            for impulse in IMPULSES:
                if selected_impulse is not None and impulse != selected_impulse:
                    continue
                try:
                    if aligned is not None:
                        profile = aligned[key]
                    else:
                        profile = profiles[key] if variant is None else variant.profile(key, profiles[key], matrix(shelf))
                    row = trial(env, shelf, products, record, key, profile, front, impulse,
                                out / f"{key}_{impulse}", catalog_profile, scan, audit_start,
                                warmup_steps=20 if aligned is None else 60, disturbance=disturbance)
                except (Rejected, RuntimeError) as exc:
                    row = dict(case=key, impulse=impulse, error=str(exc))
                finally:
                    for joint, original in limits:
                        joint.set_limits(original)
                    base.set_state_dict(initial)
                    if any(not np.allclose(matrix(products[name]), pose, atol=2e-6, rtol=0.)
                           for name, pose in stock.items()):
                        raise ValueError("full shelf did not reset to its archived stock")
                result["trials"].append(row)
                print(key, impulse, json.dumps(row.get("samples", [{}])[-1] or row, allow_nan=False), flush=True)
                if "active_view" in row:
                    print("ACTIVE_VIEW", json.dumps({k: v for k, v in row["active_view"].items()
                                                      if k != "attempts"}, allow_nan=False), flush=True)
                (out / "full_shelf_visual_readback.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", default="cuda:0", choices=("cpu", "cuda:0", "cuda:1"))
    parser.add_argument("--case", choices=sorted(PREVIEWS))
    parser.add_argument("--catalog-fit", action="store_true")
    args = parser.parse_args()
    if args.catalog_fit and args.case is None:
        parser.error("--catalog-fit requires --case with a reviewed metric CAD asset")
    run(args.assets.resolve(strict=True), args.calibration.resolve(strict=True), args.out.resolve(), args.backend,
        args.case, args.catalog_fit)
