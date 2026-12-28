import unittest

import numpy as np

from audit_depth_grasp_observation_stop import derive_stopped_probe


class ObservationStopTest(unittest.TestCase):
    def test_retime_retains_endpoint_and_stops_at_the_observation(self):
        q = np.zeros((5, 7))
        q[:, 4] = np.linspace(0, .18, len(q))
        path, speed, accel = derive_stopped_probe(q, np.tile([-1, 1], (7, 1)))
        self.assertGreater(len(path), len(q))
        np.testing.assert_allclose(path[-2:], q[[-1, -1]], atol=1e-6)
        self.assertLessEqual(speed, .65)
        self.assertLessEqual(accel, 1.75)

    def test_rejects_joint_limit_violation(self):
        q = np.zeros((3, 7))
        q[:, -1] = [0., .1, .21]
        with self.assertRaises(ValueError):
            derive_stopped_probe(q, np.tile([-.2, .2], (7, 1)))
