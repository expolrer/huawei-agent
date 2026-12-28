"""Record simulator evidence; annotation never enters the motion planner."""

import json

import cv2
import numpy as np

from dataset_station import as_array
from grasp_visibility import camera_packet


class RecoveryVideo:
    def __init__(self, out, dt, target, slot_from_world, stride=3):
        self.out = out
        self.target = target
        self.slot_from_world = slot_from_world
        self.phase = "initial_station"
        self.candidate = None
        self.stride = stride
        self.fps = 1. / (dt * stride)
        self.path = out / "recovery_annotated.mp4"
        self.writer = None
        self.index = []
        self.target_names = {getattr(s, "entity", s).name for s in target._objs}
        self.failure = None

    @staticmethod
    def project(point, camera_from_world, k, w, h):
        p = camera_from_world[:3, :3] @ point + camera_from_world[:3, 3]
        if p[2] < .015:
            return None
        pix = (k @ p)[:2] / p[2]
        if not (0 <= pix[0] < w and 0 <= pix[1] < h):
            return None
        return tuple(np.rint(pix).astype(int))

    def frame(self, env, tick, *, force=False):
        if (not force and tick % self.stride) or self.failure is not None:
            return
        if self.writer is None:
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                                          self.fps, (960, 352))
            if not self.writer.isOpened():
                self.failure = "could not open MP4 encoder"
                return
        obs = env.get_obs()
        target_pose = self.target.pose.sp.to_transformation_matrix()
        scene_center = target_pose[:3, 3] + .045 * target_pose[:3, 2]
        contacts = []
        for contact in env.scene.get_contacts():
            a, b = (getattr(s, "entity", s).name for s in contact.bodies)
            if b in self.target_names:
                a, b = b, a
            if a not in self.target_names or "gripper_finger_link" not in b:
                continue
            for point in contact.points:
                pos = getattr(point, "position", None)
                if pos is not None and np.linalg.norm(point.impulse) > .0005:
                    contacts.append((b, np.asarray(pos)))
        panels = []
        for i, camera in enumerate(("left_base_camera_link", "right_base_camera_link", "fetch_hand")):
            pose, k, (h, w) = camera_packet(obs, camera)
            inv = np.linalg.inv(pose)
            rgb = as_array(obs["sensor_data"][camera]["rgb"])[0]
            image = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR)
            point = self.project(scene_center, inv, k, w, h)
            if point is not None:
                cv2.circle(image, point, 5, (0, 210, 255), 1)
            if self.candidate is not None:
                origin, direction = self.candidate
                start = self.project(origin - .050 * direction, inv, k, w, h)
                stop = self.project(origin, inv, k, w, h)
                if start is not None and stop is not None:
                    cv2.arrowedLine(image, start, stop, (100, 250, 100), 1, tipLength=.3)
            for name, contact in contacts:
                dot = self.project(contact, inv, k, w, h)
                if dot is not None:
                    cv2.circle(image, dot, 3, (0, 200, 255) if name.startswith("l_") else (230, 60, 250), -1)
            p = cv2.resize(image, (320, 320), interpolation=cv2.INTER_NEAREST)
            label = ("LEFT HEAD", "RIGHT HEAD", "WRIST")[i]
            cv2.rectangle(p, (0, 0), (105, 22), (22, 25, 27), -1)
            cv2.putText(p, label, (7, 15), cv2.FONT_HERSHEY_SIMPLEX, .41, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(p)
        held = bool(as_array(env.agent.is_grasping(self.target)).item())
        footer = np.full((32, 960, 3), 26, dtype=np.uint8)
        text = f"{self.phase} | sim tick {tick:04d} | grasp sensor: {int(held)} | cyan/magenta: pad contacts"
        cv2.putText(footer, text, (9, 21), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
        self.writer.write(np.vstack((np.hstack(panels), footer)))
        self.index.append(dict(frame=len(self.index), tick=tick, phase=self.phase, held=held,
                               target_origin_slot_m=(self.slot_from_world @ target_pose)[:3, 3].tolist(),
                               contact_points_world=[{"finger": n, "p_m": p.tolist()} for n, p in contacts]))

    def finish(self):
        if self.writer is not None:
            self.writer.release()
        index_file = self.out / "recovery_video_frames.json"
        index_file.write_text(json.dumps(self.index, indent=2) + "\n")
        return dict(path=str(self.path) if self.index else None, frame_index=str(index_file),
                    frames=len(self.index), fps=self.fps, failure=self.failure)
