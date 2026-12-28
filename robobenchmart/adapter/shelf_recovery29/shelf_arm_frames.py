"""Check each arm frame and intervening segment in the selected shelf lane."""

from dataclasses import dataclass
import json

import numpy as np

from dataset_station import ARM
from recovery import Rejected


ARM_LINKS = tuple(joint.removesuffix("_joint") + "_link" for joint in ARM) + ("gripper_link",)


@dataclass(frozen=True)
class ShelfCell:
    x_min: float
    x_max: float
    front: float
    back: float
    floor: float
    ceiling: float | None
    margin: float = .002

    def __post_init__(self):
        values = (self.x_min, self.x_max, self.front, self.back, self.floor, self.margin)
        if not (np.isfinite(values).all() and .0 <= self.margin <= .010
                and self.x_max - self.x_min > 2. * self.margin and self.back > self.front + self.margin
                and (self.ceiling is None or (np.isfinite(self.ceiling)
                     and self.ceiling - self.floor > 2. * self.margin))):
            raise ValueError("invalid shelf-lane constraint")

    def entered_segment(self, a, b):
        a, b = np.asarray(a), np.asarray(b)
        if a[1] < self.front and b[1] < self.front:
            return ()
        if a[1] < self.front:
            a = a + (b - a) * ((self.front - a[1]) / (b[1] - a[1]))
        elif b[1] < self.front:
            b = b + (a - b) * ((self.front - b[1]) / (a[1] - b[1]))
        return a, b

    def clearance(self, p):
        x, y, z = map(float, p)
        distances = {"left": x - self.x_min, "right": self.x_max - x,
                     "back": self.back - y, "floor": z - self.floor}
        if self.ceiling is not None:
            distances["ceiling"] = self.ceiling - z
        face = min(distances, key=distances.get)
        return face, distances[face] - self.margin


def cell_from_verified_shelf(root, nominal):
    import trimesh

    from full_shelf_recovery_probe import checked
    from verified_shelf_variant import SHA, WIDE_MESH_NAME

    records = json.loads(checked(root / "manifest.json", SHA["manifest.json"]))["placement_records"]
    x = float(np.mean(nominal[:, 0]))
    z = float(nominal[0, 2] + .004)
    matching = [r for r in records if r["row"] == 1 and r["collision_min_m"][0] <= x <= r["collision_max_m"][0]
                and abs(r["collision_min_m"][2] - z) < .007]
    if len(matching) != 1:
        raise Rejected("target does not identify one verified shelf lane")
    level, col = matching[0]["level"], matching[0]["column"]
    boxes = {}
    for row in records:
        if row["level"] != level:
            continue
        key = row["column"]
        lo, hi = boxes.get(key, (np.inf, -np.inf))
        boxes[key] = (min(lo, row["collision_min_m"][0]), max(hi, row["collision_max_m"][0]))
    mesh_file = root / "scene" / WIDE_MESH_NAME
    checked(mesh_file, SHA["scene/" + WIDE_MESH_NAME])
    mesh = trimesh.load(mesh_file, force="scene").to_mesh()
    centers = mesh.triangles_center[:, 2]
    wide = mesh.area_faces > .10
    deck = wide & (mesh.face_normals[:, 2] > .99) & (abs(centers - z) < .003)
    if np.count_nonzero(deck) < 2:
        raise Rejected("target shelf does not have a verified deck plane")
    low = mesh.triangles[deck].min(axis=(0, 1))
    high = mesh.triangles[deck].max(axis=(0, 1))
    if not np.isclose(mesh.area_faces[deck].sum(), np.prod(high[:2] - low[:2]), rtol=.005):
        raise Rejected("target deck is not the verified rectangular surface")
    left, right = boxes[col]
    lo_x = (boxes[col-1][1] + left) / 2. if col - 1 in boxes else low[0]
    hi_x = (boxes[col+1][0] + right) / 2. if col + 1 in boxes else high[0]
    faces = centers[wide & (mesh.face_normals[:, 2] < -.99) & (centers > z + .08)]
    if not len(faces) and any(row["level"] > level for row in records):
        raise Rejected("could not locate the underside of the upper deck")
    ceiling = float(faces.min()) if len(faces) else None
    return ShelfCell(float(lo_x), float(hi_x), float(low[1]), float(high[1]), float(high[2]), ceiling)


class ShelfArmFrames:
    def __init__(self, checker, cell):
        self.cell = cell
        self.seed = checker.start.copy()
        self.indices = checker.indices
        self.fk = checker.pp.pinocchio_model
        names = self.fk.get_link_names()
        if any(names.count(link) != 1 for link in ARM_LINKS):
            raise Rejected("kinematics model lacks a unique frame for each of the seven arm axes")
        self.links = [names.index(link) for link in ARM_LINKS]
        self.shelf_from_plan = np.linalg.inv(checker.scene.plan_from_slot)

    def poses(self, arm):
        q = self.seed.copy()
        q[self.indices] = arm
        self.fk.compute_forward_kinematics(q)
        matrices = np.stack([self.shelf_from_plan @ self.fk.get_link_pose(i).to_transformation_matrix()
                             for i in self.links])
        if not np.isfinite(matrices).all():
            raise Rejected("non-finite link pose in shelf frame")
        return matrices

    def audit(self, start, path):
        path, start = np.asarray(path, dtype=float), np.asarray(start, dtype=float)
        if path.ndim != 2 or path.shape[1] != 7 or len(path) == 0 or start.shape != (7,):
            raise ValueError("shelf arm sweep requires a seven-joint start and path")
        previous = np.vstack((start, path[:-1]))
        probes = np.vstack((start, np.stack(((previous + path) * .5, path), axis=1).reshape(-1, 7)))
        entries, worst = {}, None
        for i, arm in enumerate(probes):
            frames = self.poses(arm)
            points = frames[:, :3, 3]
            for link, pose in zip(ARM_LINKS, frames):
                if pose[1, 3] >= self.cell.front and link not in entries:
                    entries[link] = dict(sample=i, shelf_from_frame=pose.tolist())
            for j, (a, b) in enumerate(zip(points[:-1], points[1:])):
                for point in self.cell.entered_segment(a, b):
                    face, margin = self.cell.clearance(point)
                    if worst is None or margin < worst["margin_m"]:
                        worst = dict(sample=i, from_link=ARM_LINKS[j], to_link=ARM_LINKS[j+1],
                                     face=face, margin_m=margin, shelf_m=point.tolist())
        return dict(status="shelf_arm_frames_passed" if worst is None or worst["margin_m"] >= 0.
                    else "shelf_arm_frames_rejected", samples=len(probes), entered_frames=entries, worst=worst)


EXIT_LINKS = ARM_LINKS + ("l_gripper_finger_link","r_gripper_finger_link")


def exit_clearance(cell, vertices):
    """Positive means the entire link is on the aisle side of the front plane."""
    margins={}
    for link in EXIT_LINKS:
        points=np.asarray(vertices.get(link),float)
        if (points.ndim!=2 or points.shape[1]!=3 or not len(points)
                or not np.isfinite(points).all()):
            raise Rejected("missing withdrawal geometry: "+link)
        margins[link]=float(cell.front-np.max(points[:,1]))
    closest=min(margins,key=margins.get)
    return dict(clear=margins[closest]>=cell.margin, closest=closest,
                minimum_m=margins[closest], by_link_m=margins)


def measured_exit(checker,q):
    from grasp_visibility import shape_mesh
    q=np.asarray(q,float)
    if q.shape!=checker.start.shape or not np.isfinite(q).all():
        raise Rejected("invalid withdrawal configuration")
    robot=checker.pp.robot
    robot.set_qpos(q,True)
    checker.world.set_qpos_all(q[checker.indices])
    shelf=np.linalg.inv(checker.scene.plan_from_slot)
    parts={}
    for obj in robot.get_fcl_model().get_collision_objects():
        if obj.name not in EXIT_LINKS:
            continue
        for shape,offset in zip(obj.shapes,obj.shape_poses,strict=True):
            transform=shelf@(obj.pose*offset).to_transformation_matrix()
            mesh=shape_mesh(shape.get_collision_geometry())
            parts.setdefault(obj.name,[]).append(np.asarray(mesh.vertices)@transform[:3,:3].T+transform[:3,3])
    return exit_clearance(checker.shelf_arm_frames.cell,{k:np.vstack(v) for k,v in parts.items()})


def require_arm_frames(checker, start, path, evidence):
    guard = getattr(checker, "shelf_arm_frames", None)
    if guard is not None:
        report = guard.audit(start, path)
        evidence["shelf_arm_frames"] = report
        if report["status"] != "shelf_arm_frames_passed":
            row = report["worst"]
            raise Rejected(f"shelf lane {row['face']} violated by {row['from_link']} to {row['to_link']} "
                           f"at sample {row['sample']} ({row['margin_m']*1000:.2f} mm)")
