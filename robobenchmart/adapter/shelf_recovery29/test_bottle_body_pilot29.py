import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from bottle_body_pilot29 import staged_pose, tilted_in_front_lane


class FrontBottleAdmission(unittest.TestCase):
    def test_only_still_tilted_bottle_near_deck_and_in_lane_is_admitted(self):
        nominal = np.array([[-.035, -.04, .6], [.035, .04, .8]])
        pose = np.eye(4)
        pose[:3, 3] = [0., -.03, .604]
        self.assertFalse(tilted_in_front_lane(pose, nominal, .08)[0])
        pose[:3, :3] = Rotation.from_euler("x", 22., degrees=True).as_matrix()
        admitted, tilt = tilted_in_front_lane(pose, nominal, .08)
        self.assertTrue(admitted)
        self.assertAlmostEqual(tilt, 22.)
        for position in ([.05, -.03, .604], [0., -.03, .55], [0., -.13, .604], [0., .05, .604]):
            with self.subTest(position=position):
                pose[:3, 3] = position
                self.assertFalse(tilted_in_front_lane(pose, nominal, .08)[0])

    def test_fixture_tilts_into_the_shelf_and_starts_above_deck(self):
        nominal = np.array([[-.04, -.04, .60], [.04, .04, .84]])
        vertices = np.array([[0., -.03, 0.], [0., .03, 0.], [0., 0., .23]])
        pose = staged_pose(np.eye(4), vertices, nominal)
        self.assertGreater(pose[1, 2], 0.)
        self.assertAlmostEqual(pose[1, 3], -.022)
        self.assertAlmostEqual(np.min((vertices @ pose[:3, :3].T + pose[:3, 3])[:, 2]), .6045)
