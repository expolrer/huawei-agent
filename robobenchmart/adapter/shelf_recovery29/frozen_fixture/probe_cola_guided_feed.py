"""Evaluate the Coca-Cola lane with physically released anti-pressure gates."""

import argparse
import copy
from functools import partial
import json
from pathlib import Path
import shutil
import subprocess

import diagnose_depth_grasp_station_lock as station
import evaluate_depth_grasp_depth_spacing as depth
import evaluate_depth_grasp_lateral_spacing as base
import probe_depth_grasp_gravity_feed as feed
from render_depth_grasp_paired_review import encoder


KEY = (2, 1)
OLD = Path("/work/storage/depth/dit103_feed_priority_oyboo9")
OLD_RESULTS_SHA = "f58349f8d9d2a4bc6308a70ccf8259cdfce7eec73bd0347c84e0137e1f8ce9ef"
OLD_VIDEO_SHA = "09ce38b3e45b5de24abde98ca0dca7eda779196137185d3208ab97ce13aff1b0"
SLOPE = 10.
SPRITE_SHIFT_M = .04
STOP_HEIGHT_M = .010
GATE_SIDE_TRAVEL_M = .081
GATE_OPEN_TICKS = 22


def name_is_sprite(name):
    return name.startswith("food.DRINKS_SODA.SpritePETProxy:0:1:1:")


def variant_graph(original):
    graph = copy.deepcopy(original)
    edited = []
    for _, name, data in graph["graph"]:
        if name_is_sprite(name):
            data["matrix"][0][3] += SPRITE_SHIFT_M
            edited.append(name)
    if len(edited) != 3:
        raise ValueError("Expected exactly the three neighboring Sprite instances")
    return graph, edited


class GuidedTray(feed.Tray):
    rail_half_height_m = .009
    dock_friction = (.16, .13, 0.)

    def __init__(self, sim, env, lane, shelf, angle, *, lower_rails=False, grippy_dock=False):
        import numpy as np
        if lower_rails:
            self.rail_half_height_m = .005
        if grippy_dock:
            self.dock_friction = (.26, .21, 0.)
        if angle != SLOPE:
            raise ValueError("The run must not increase the angle")
        super().__init__(sim, env, lane, shelf, angle)
        self.parts = list(feed.CONTACT_PARTS)
        self.gates = {}
        self.closed = set()
        half_h, half_x = self.rail_half_height_m, .002
        for side, name in ((-1, "left"), (1, "right")):
            x = self.middle_x + side * self.width / 2
            start, end = self.stop_y - .010, self.dock_end
            ident = f"cola_guide_{name}_dock"
            self.box(ident, [x, (start + end) / 2, self.dock_z + half_h - .002], np.eye(3),
                     [half_x, (end - start) / 2, half_h], (.28, .18, 0.), (.29, .50, .55))
            self.parts.append(ident)
            l = (self.end_y - self.dock_end) / self.R[1, 1]
            ident = f"cola_guide_{name}_ramp"
            self.box(ident, self.anchor + [x-self.middle_x, 0., 0.] + self.R @ [0., l/2, half_h-.002], self.R,
                     [half_x, l/2, half_h], (.28, .18, 0.), (.29, .50, .55))
            self.parts.append(ident)
        for i in (1, 2):
            lead = self.vertices(self.pending[i - 1])
            held = self.vertices(self.pending[i])
            max_front = float(lead[:, 1].max())
            min_rear = float(held[:, 1].min())
            y = min_rear - .010
            if y - max_front < .014:
                raise sim.Rejected(f"No safe gap for gate {i+1}: {y - max_front:.4f} m")
            z = self.dock_z + max(y - self.dock_end, 0.) * np.tan(np.deg2rad(angle))
            center = np.array([self.middle_x, y, z + .085])
            root = f"cola_gate_{i+1}"
            mat = sim.sapien.physx.PhysxMaterial(.25, .17, 0.)
            builder = self.b.scene.sub_scenes[0].create_actor_builder()
            builder.add_box_collision(half_size=[.017, .003, .064], material=mat)
            renderer = sim.sapien.render.RenderMaterial(base_color=[.79, .43, .16, 1.])
            builder.add_box_visual(half_size=[.017, .003, .064], material=renderer)
            builder.set_initial_pose(self.pose_at(center))
            e = builder.build_kinematic(name=root)
            actuator = e.find_component_by_type(sim.sapien.physx.PhysxRigidDynamicComponent)
            if e.name != root or actuator is None or not actuator.kinematic:
                raise ValueError("No physical kinematic gate")
            actor = self.pending[i]
            self.gates[actor] = (e, actuator, center)
            self.closed.add(actor)
            self.parts.append(root)
        self.fixture_names = tuple(self.parts)
        self.open_events = []
        self.by_gate_min_m = {}
        self.b.scene.update_render()

    def box(self, name, center, rotation, half, friction, rgb):
        if name == "feed_level_dock":
            friction = self.dock_friction
        elif name == "feed_front_stop":
            center = list(center)
            half = list(half)
            center[2] -= (feed.LIP_HEIGHT - STOP_HEIGHT_M) / 2
            half[2] -= (feed.LIP_HEIGHT - STOP_HEIGHT_M) / 2
        return super().box(name, center, rotation, half, friction, rgb)

    def pose_at(self, center):
        import numpy as np
        mat = np.eye(4)
        mat[:3, 3] = center
        return self.sim.pose(self.frame @ mat)

    def local_y(self, a):
        return float((self.actors[a].pose.sp.p - self.frame[:3, 3]) @ self.frame[:3, 1])

    def check_waiting_stock(self):
        for a in self.closed:
            offset = self.local_y(a) - self.gates[a][2][1]
            self.by_gate_min_m[a] = min(self.by_gate_min_m.get(a, offset), offset)
            if offset < .010:
                raise self.sim.Rejected("A trailing bottle entered the front side of a closed gate")

    def release(self, job, cap, arm, grip, on_frame):
        import numpy as np
        a = job["actor"]
        if a not in self.closed or any(self.pending.index(a) > self.pending.index(x) for x in self.closed):
            raise ValueError("Wrong gate or release order")
        start_y = self.local_y(a)
        gate, actuator, origin = self.gates[a]
        target = origin.copy()
        target[0] -= GATE_SIDE_TRAVEL_M
        self.closed.remove(a)
        for i in range(1, GATE_OPEN_TICKS + 1):
            u = i / GATE_OPEN_TICKS
            actuator.set_kinematic_target(self.pose_at(origin + (target - origin) * (3*u*u - 2*u*u*u)))
            cap.tick(arm, grip)
            on_frame(i)
        actual = (gate.pose.p - self.frame[:3, 3]) @ self.frame[:3, :3]
        pose_error = float(np.linalg.norm(actual - target))
        if pose_error > .001:
            raise self.sim.Rejected("Feed gate did not physically reach its open position")
        info = dict(actor=a, ticks=GATE_OPEN_TICKS, start_y_m=start_y,
                    measured_gate_open_error_m=pose_error, source="kinematic_gate_only_then_gravity")
        self.open_events.append(info)
        return info

    def report(self):
        return dict(slope_deg=self.angle, front_stop_m=STOP_HEIGHT_M, physical_side_guide_rails=4, guide_above_deck_m=2*self.rail_half_height_m-.002,
                    dock_friction=self.dock_friction,
                    gates_started_closed=2, rear_center_min_clearance_from_closed_gates_m=self.by_gate_min_m,
                    opened_gates=self.open_events, no_stock_teleport_during_feed=True)


class RollerGuidedTray(GuidedTray):
    radius = .0042
    pitch = .0108

    def __init__(self, sim, env, lane, shelf, angle):
        import numpy as np
        super().__init__(sim, env, lane, shelf, angle)
        sapien = sim.sapien
        builder = self.b.scene.sub_scenes[0].create_articulation_builder()
        builder.set_initial_pose(self.pose_at([0., 0., 0.]))
        root = builder.create_link_builder()
        root.set_name("cola_roller_mount")
        names = []
        material = sapien.physx.PhysxMaterial(.48, .36, 0.)
        visual = sapien.render.RenderMaterial(base_color=[.35,.60,.61,1.])
        for i, y in enumerate(np.arange(self.dock_end + .014, self.end_y, self.pitch)):
            n = f"cola_roller_{i:02}"
            child = builder.create_link_builder(root)
            child.set_name(n)
            child.set_joint_name(f"{n}_bearing")
            z = self.dock_z + (y - self.dock_end) * np.tan(np.deg2rad(angle))
            center = np.asarray([self.middle_x, y, z]) - self.radius * self.n
            child.set_joint_properties("revolute_unwrapped", [[-1200., 1200.]], sapien.Pose(p=center),
                                       sapien.Pose(), friction=0., damping=0.)
            half_len = self.width / 2 - .006
            child.add_cylinder_collision(radius=self.radius, half_length=half_len, material=material)
            child.add_cylinder_visual(radius=self.radius, half_length=half_len, material=visual)
            names.append(n)
        self.rollers = builder.build(fix_root_link=True)
        links = {link.entity.name:link for link in self.rollers.get_links()}
        if not set(names) <= links.keys() or self.rollers.get_qpos().shape != (len(names),):
            raise ValueError("Passive rollers did not build as individual free bearings")
        for joint in self.rollers.get_active_joints():
            joint.set_friction(0.)
            joint.set_drive_properties(0., 0., force_limit=0.)
            joint.set_max_velocity(140.)
            if joint.friction != 0. or joint.force_limit != 0.:
                raise ValueError("Unexpected bearing friction or powered drive")
        for name in names:
            for shape in links[name].collision_shapes:
                shape.set_contact_offset(.0012)
                shape.set_rest_offset(0.)
        self.roll_peak = 0.
        self.fixture_names = (*self.fixture_names, *names)
        self.num_rollers = len(names)
        self.b.scene.update_render()

    def box(self, name, center, rotation, half, friction, rgb):
        if name == "feed_ramp":
            center = center.copy()
            center[2] -= .016
        return super().box(name, center, rotation, half, friction, rgb)

    def check_waiting_stock(self):
        import numpy as np
        super().check_waiting_stock()
        if hasattr(self, "rollers"):
            self.roll_peak = max(self.roll_peak, float(np.max(np.abs(self.rollers.get_qpos()))))

    def report(self):
        return dict(super().report(), passive_rollers=self.num_rollers, peak_roller_rotation_rad=self.roll_peak,
                    roller_drive="none")


def proof_for_shelf(ctx, env, lane, sprite_actors):
    import numpy as np
    env.reset(seed=1, options={"reconfigure":True})
    rack, measured = ctx["scene_bounds"](env)
    if not np.allclose(rack, ctx["rack"], atol=.0002, rtol=0):
        raise ValueError("Original rack geometry changed")
    soda = [k for k in measured if "PepsiPETProxy:0:1:2:" in k]
    coke = [j["actor"] for j in lane]
    if any(len(a) != 3 for a in (soda, sprite_actors, coke)):
        raise ValueError("Bad neighboring stock count")
    def gap(left, right):
        return float(min(measured[k][0][0] for k in right) - max(measured[k][1][0] for k in left))
    left, right = gap(coke, sprite_actors), gap(sprite_actors, soda)
    if left < .110 or right < .030:
        raise ValueError(f"Insufficient product spacing after Sprite move: {left}, {right}")
    return dict(measured_cola_sprite_gap_m=left, measured_sprite_pepsi_gap_m=right,
                sprite_shift_m=SPRITE_SHIFT_M, reconstructed_previous_cola_sprite_gap_m=left-SPRITE_SHIFT_M)


def check(out, rollers=False, **ctx):
    if (base.digest(OLD / "results.json") != OLD_RESULTS_SHA
            or base.digest(OLD / "verified_preview/preview_receipt.json") != OLD_VIDEO_SHA):
        raise ValueError("Prior Coca-Cola comparison changed")
    src_r = station.SOURCE / "level_2_column_01"
    lane, = (l for l in ctx["lanes"] if (l[0]["level"], l[0]["column"]) == KEY)
    src, scene, env_product = station.depth_entry(ctx, lane, src_r, KEY)
    graph, names = variant_graph(base.read(src / base.GRAPH))
    edited = {"[ENV#0]_" + k for k in names}
    for item in scene["placement_records"]:
        if item["actor"] in edited:
            for key in ("collision_min_m", "collision_max_m"):
                item[key][0] += SPRITE_SHIFT_M
    base.save(out / "protocol.json", dict(
        study="cola_guide_with_retracting_gates_and_passive_rollers_v2" if rollers else
              "cola_guide_with_retracting_gates_v1", source_result_sha256=OLD_RESULTS_SHA,
        checkpoint_sha256=base.MODEL_SHA, slope_deg=SLOPE, gate_lateral_travel_m=GATE_SIDE_TRAVEL_M,
        gate_ticks=GATE_OPEN_TICKS, shifted_actors=sorted(edited), sprite_shift_m=SPRITE_SHIFT_M,
        fixed=station.JOINTS, front_stop_height_m=STOP_HEIGHT_M, other_lanes_unmodified=True,
        physical_gravity_feed_only=True, no_release_until_verified_clear=True, use_gt_mask=True,
        rear_support_passive_rollers=rollers))
    preview = out / "verified_preview"
    preview.mkdir()
    sim = ctx["sim"]

    def run(folder, video, passive, limit=3):
        cfg = station.copy_scene(src, folder)
        base.save(cfg / base.GRAPH, graph)
        print(f"COLA START {folder.name}", flush=True)
        with depth.environment(sim, cfg, env_product) as env:
            spacing = proof_for_shelf(ctx, env, lane, sorted(edited))
            base.save(folder / "layout_check.json", spacing)
            with encoder(preview / video) as stream:
                record = feed.cycle(ctx, env, lane, scene, SLOPE, passive, stream,
                                    policy_limit=limit, tray_factory=RollerGuidedTray if rollers else GuidedTray)
        for j, row in enumerate(record["picks"], 1):
            if "trace" in row:
                trace = f"pick_{j}_trace.json"
                base.save(folder / trace, row.pop("trace"))
                row["trace_file"] = trace
        base.save(folder / "result.json", record)
        return record, spacing

    passive, spacing = run(out / "mechanical", "cola_feed_after.mp4", True)
    print("COLA MECHANICAL " + json.dumps(passive), flush=True)
    record = dict(mechanical=passive, geometry=spacing)
    base.save(out / "results.json", record)
    active = None
    if passive["picks"]:
        active, _ = run(out / "policy", "cola_after.mp4", False, len(passive["picks"]))
        record["policy"] = active
        base.save(out / "results.json", record)
        print("COLA POLICY " + json.dumps(active), flush=True)
    old = base.read(OLD / "verified_preview/preview_receipt.json")["pairs"]["cola"]["clips"]
    for item, name in (("before", "cola_feed_before.mp4"), ("after", "cola_before.mp4")):
        source = OLD / "verified_preview" / old[item]["file"]
        if base.digest(source) != old[item]["sha256"]:
            raise ValueError("Original replay file changed")
        shutil.copyfile(source, preview / name)
    def item(filename, text):
        path = preview / filename
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"],
                       check=True)
        return dict(file=filename, sha256=base.digest(path), gap_m=[], held_exits=0, caption=text)
    videos = {"mechanical": dict(title="机械补货 · 不计 DiT 成绩", clips={
        "before": item("cola_feed_before.mp4", "旧前挡：三件在架，首件未达到停稳门槛。"),
        "after": item("cola_feed_after.mp4", f"新导向槽和分料挡{'，含无动力滚轮' if rollers else ''}："
                      f"{len(passive['picks'])} 件通过停稳。"
                      "仅在机械对照中由程序移除已停稳前件，不计抓取。")})}
    if active is not None:
        picks = active["picks"]
        grasp = sum(j["stable_grasp"] for j in picks)
        held = sum(j["held_clear"] for j in picks)
        close = sum(j["first_strong_close"] is not None for j in picks)
        videos["policy"] = dict(title="DiT 103 · 首排抓取", clips={
            "before": item("cola_before.mp4", "上一轮只放首瓶的诊断；接近时碰到雪碧，未闭爪。"),
            "after": item("cola_after.mp4", f"三件在架；实际发起 {len(picks)} 次，强闭爪 {close}，"
                          f"稳定持物 {grasp}，完整退架 {held}。")})
    base.save(preview / "preview_receipt.json", dict(comparison_kind="cola_guided_feed", pairs=videos, video_errors={}))
    base.save(out / "status.json", dict(state="finished", passive_slots=len(passive["picks"]),
                                      policy_attempts=len(active["picks"]) if active else 0, video_pairs=len(videos)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rebuilt", type=Path)
    parser.add_argument("--bind")
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument("--token")
    parser.add_argument("--passive-rollers", action="store_true")
    args = parser.parse_args()
    if args.bind:
        depth.serve(args.output, args.bind, args.port, args.token, 120)
    else:
        base.evaluate(args.output, args.rebuilt, depth_trial=partial(check, args.output, args.passive_rollers))
