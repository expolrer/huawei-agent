"""Rescreen a standing joint route with visual recentering and fixed right-finger shape."""

from itertools import product
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from cherry_body_station_resume29 import verified_station_path
from cherry_body_support29 import first_body_touch
from cherry_visual_retarget29 import palm_matrix, tip_pose_segment, translated_prefix
from dataset_station import as_array
from recovery import Rejected


RIGHT = "r_gripper_finger_link"


def check_visual_translation(refit, pose, family):
    row = refit["recenter"]
    if (row["status"] != "visual_center_confirmed" or not row["uses_only_depth_cad"]
            or not row["trajectory_recheck_required"] or len(family) != refit["original_hypotheses"]
            or "wrist" not in refit["calibrated_views"] or len(refit["calibrated_views"]) < 2
            or not all(row["scores"][v]["holdout"]["eligible"] for v in refit["calibrated_views"])):
        raise Rejected("visual recenter did not pass independent calibrated depth checks")
    center = np.asarray(row["pose_shelf"], dtype=float)
    shift = np.asarray(row["shift_shelf_m"], dtype=float)
    if (center.shape != (4, 4) or shift.shape != (3,) or not np.isfinite(shift).all()
            or np.max(abs(shift)) > .003 or not np.allclose(center[:3, 3] - pose[:3, 3], shift, atol=1e-8, rtol=0.)
            or not np.allclose(center[:3, :3], pose[:3, :3], atol=1e-8, rtol=0.)
            or not np.array_equal(center[3], pose[3])):
        raise Rejected("visual recenter changed more than its reviewed translation")
    updated = family.copy()
    updated[:, :3, 3] += shift
    return center, updated


class CalibratedRightPair:
    def __init__(self, checker):
        from dsynth.planning.utils import SapienPlanningWorldV2

        static_geometry = SapienPlanningWorldV2.convert_physx_component(checker.b.agent.finger2_link._objs[0])
        if static_geometry is None or len(static_geometry.shapes) != 1:
            raise Rejected("right finger does not match the reviewed single-piece collision asset")
        self.checker = checker
        self.fixed_geometry = static_geometry.shapes[0].get_collision_geometry()
        self.local_shape_poses = static_geometry.shape_poses
        self.right_id = next((i for i, link in enumerate(checker.pp.robot.get_fcl_model().get_collision_objects())
                              if link.name == RIGHT), None)
        if self.right_id is None:
            raise Rejected("no registered right-finger planning link")

    def query(self, request):
        from mplib.collision_detection.fcl import CollisionObject, FCLObject, collide

        world = self.checker.world
        item = self.checker.label
        pair = {RIGHT, item}
        original = world.check_collision(request)
        kept = [c for c in original if {c.link_name1, c.link_name2} != pair]
        if kept:
            return kept
        # Reuse only link-local shape data. The planned link transform comes from joint kinematics.
        link = self.checker.pp.robot.get_fcl_model().get_collision_objects()[self.right_id]
        proxy = FCLObject(RIGHT, link.pose, [CollisionObject(self.fixed_geometry)], self.local_shape_poses)
        hit = collide(proxy, world.get_object(item), request)
        if hit.is_collision():
            kept.append(SimpleNamespace(link_name1=RIGHT, link_name2=item, res=hit))
        return kept

    def probe_view(self):
        checker = self.checker
        world = SimpleNamespace(check_collision=self.query, set_qpos_all=checker.world.set_qpos_all)
        return SimpleNamespace(world=world, pp=checker.pp, place=checker.place, scene=checker.scene,
                               label=checker.label, indices=checker.indices)


def rescreen(checker, pose, family, model, receipt, refit, station_start, progress, *, retarget=False,
             upward_retarget=False, clock_retarget=False):
    from mplib.collision_detection.fcl import CollisionRequest

    start = checker.start.copy()
    indices = checker.indices
    origin, hypotheses = check_visual_translation(refit, pose, family)
    active = checker.b.agent.robot.get_active_joints()[4:]
    limits = np.stack([as_array(active[i].get_limits())[0] for i in indices])
    row, nodes, dense, _ = verified_station_path(receipt, station_start[indices], limits, len(family))
    end = station_start.copy()
    end[indices] = nodes[-1]
    drive = np.asarray(row["drive"])
    height = float(model.z[-1])
    surface = model.support_points(96)
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    report = dict(status="recentered_calibrated_contact_rejected", corrected_pose=origin.tolist(),
                  hypotheses=len(hypotheses), contact_hypotheses=[], corridor_hypotheses=0,
                  arm_commands=0, contact_commands=0, checked_prefix_samples=len(dense),
                  local_nominal_trials=[])
    try:
        pair = CalibratedRightPair(checker)
        view = pair.probe_view()
        rotation = checker.scene.plan_from_slot[:3, :3]

        def clear_shift(variant, shift):
            for q in shift:
                checker.place(variant, q)
                if pair.query(request):
                    return False
            return True

        accepted = False
        options = (product((-.001,), (0.,), (-8., -4., 4., 8.)) if clock_retarget else
                   product((-.001, -.002), (.28, .44), (0.,)) if upward_retarget else
                   product((-.001, -.002, -.003, -.004) if retarget else (0.,), (0.,), (0.,)))
        for z, up, clock in options:
            steered = drive + [0., 0., up]
            steered /= np.linalg.norm(steered)
            trial = dict(down_shelf_m=float(-z), vertical_bias=up, drive=steered.tolist(), wrist_clock_deg=clock)
            report["local_nominal_trials"].append(trial)
            try:
                shift = [end]
                if clock:
                    palm = palm_matrix(checker, end)
                    local_tip = np.array([0., end[checker.jaws[1]] + .00685, .031])
                    tip = palm[:3, :3] @ local_tip + palm[:3, 3]
                    retreat = tip - .004 * (rotation @ drive)
                    axes = palm[:3, :3]
                    rolled = Rotation.from_rotvec(np.deg2rad(clock) * axes[:, 2]).as_matrix() @ axes
                    shift.extend(tip_pose_segment(checker, shift[-1], retreat, axes, local_tip, limits))
                    shift.extend(tip_pose_segment(checker, shift[-1], retreat, rolled, local_tip, limits))
                    shift.extend(tip_pose_segment(checker, shift[-1], tip, rolled, local_tip, limits))
                if z:
                    shift.extend(translated_prefix(checker, shift[-1], rotation @ [0., 0., z], limits, .00015))
                if not clear_shift(origin, shift):
                    trial["status"] = "shift_already_in_contact"
                    continue
                q = shift[-1]
                route = [q, *translated_prefix(checker, q, rotation @ steered * .008, limits, .000075)]
                trial["touch"] = first_body_touch(view, origin, route, RIGHT, steered, request, height, surface)
                trial["status"] = trial["touch"]["status"]
                if trial["status"] != "body_first_touch":
                    continue
                trial["contact_hypotheses"] = []
                priority = [i for i in (5, 7) if i < len(hypotheses)] if clock_retarget else []
                order = [*priority, *(i for i in range(len(hypotheses)) if i not in priority)]
                for index in order:
                    variant = hypotheses[index]
                    if not clear_shift(variant, shift):
                        trial["failed_contact"] = dict(index=index, status="local_shift_already_in_contact")
                        break
                    touch = first_body_touch(view, variant, route, RIGHT, steered, request, height, surface)
                    if touch["status"] != "body_first_touch":
                        trial["failed_contact"] = dict(index=index, **touch)
                        break
                    trial["contact_hypotheses"].append(dict(index=index, sample=touch["sample"],
                                                             min_lever_m=min(w["minimum_righting_lever_m"]
                                                                             for w in touch["witnesses"])))
                    if len(trial["contact_hypotheses"]) % 5 == 0:
                        progress(report)
                else:
                    report["contact_hypotheses"] = sorted(trial["contact_hypotheses"], key=lambda row: row["index"])
                    report["local_shift_arm_rad"] = [a[indices].tolist() for a in shift]
                    report["drive_shelf"] = steered.tolist()
                    accepted = True
                    break
            except Rejected as exc:
                trial.update(status="shift_rejected", reason=str(exc))
            finally:
                progress(report)
        if not accepted:
            return report
        for index, variant in enumerate(hypotheses):
            checker.place(variant, station_start)
            for tick, q in enumerate([station_start[indices], *dense]):
                checker.world.set_qpos_all(q)
                if checker.world.check_collision():
                    report["failed_corridor"] = dict(index=index, sample=tick)
                    return report
            report["corridor_hypotheses"] = index + 1
            progress(report)
        report["status"] = "recentered_calibrated_contact_checked"
    except Rejected as exc:
        report["reason"] = str(exc)
    finally:
        checker.start = start
        checker.place(pose, start)
        progress(report)
    return report
