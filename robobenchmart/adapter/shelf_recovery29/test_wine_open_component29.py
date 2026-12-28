import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from wine_open_component29 import bounded_speed, component_poses, project_shelf_motion


class WineComponentTest(unittest.TestCase):
    def test_rotation_fixes_contact_and_translation_has_no_rotation(self):
        begin = np.eye(4)
        begin[:3, 3] = [.45, -.2, .7]
        target = begin.copy()
        target[:3, :3] = Rotation.from_euler("y", 1.8, degrees=True).as_matrix()
        target[:3, 3] += [.001, .002, -.003]
        contact = np.array([.465, -.2, .725])
        roll, translate = component_poses(begin, [target], contact)
        local_contact = np.linalg.solve(begin, np.r_[contact, 1.])
        np.testing.assert_allclose(roll[0] @ local_contact, np.r_[contact, 1.])
        np.testing.assert_allclose(translate[0, :3, :3], begin[:3, :3])
        np.testing.assert_allclose(roll[0, :3, 3] + translate[0, :3, 3] - begin[:3, 3], target[:3, 3])
        np.testing.assert_allclose(roll[0, :3, :3], target[:3, :3])

    def test_speed_check_includes_acceleration_from_rest(self):
        q = np.zeros(7)
        path = np.zeros((4, 7))
        path[:, 0] = np.linspace(.0006, .0024, 4)
        self.assertTrue(bounded_speed(q, path, .05))
        path[:, 0] += .001
        self.assertFalse(bounded_speed(q, path, .05))

    def test_projection_uses_shelf_axes_not_robot_axes(self):
        frame = np.eye(4)
        frame[:3, :3] = Rotation.from_euler("z", 43., degrees=True).as_matrix()
        target = np.eye(4)
        movement = np.array([.0002, -.0004, .0007])
        target[:3, 3] = frame[:3, :3] @ movement
        lateral = project_shelf_motion(np.eye(4), target[None], frame, "lateral")[0]
        sagittal = project_shelf_motion(np.eye(4), target[None], frame, "sagittal")[0]
        depth = project_shelf_motion(np.eye(4), target[None], frame, "depth")[0]
        height = project_shelf_motion(np.eye(4), target[None], frame, "height")[0]
        np.testing.assert_allclose(frame[:3, :3].T @ lateral[:3, 3], [.0002, 0., 0.], atol=1e-12)
        np.testing.assert_allclose(frame[:3, :3].T @ sagittal[:3, 3], [0., -.0004, .0007], atol=1e-12)
        np.testing.assert_allclose(lateral[:3, 3] + sagittal[:3, 3], target[:3, 3])
        np.testing.assert_allclose(depth[:3, 3] + height[:3, 3], sagittal[:3, 3])


if __name__ == "__main__":
    unittest.main()
