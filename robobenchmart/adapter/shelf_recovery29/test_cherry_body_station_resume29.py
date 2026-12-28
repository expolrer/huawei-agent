import unittest

import numpy as np

from cherry_body_station_resume29 import verified_station_path
from recovery import Rejected


class StationResumeTest(unittest.TestCase):
    def setUp(self):
        self.arm = np.zeros(7)
        self.limits = np.array([[-1., 1.]] * 7)
        self.branch = dict(stage="pose_family", nominal_touch=dict(status="body_first_touch"),
                           verified_hypotheses=20, nodes_rad=[self.arm.tolist(), [.012] * 7], samples=2)
        self.receipt = dict(connector_origin="dataset_station", raised_palm=True, geometry_only=True,
                            high_contact_feedback=True, pose_hypotheses=114, arm_commands=0,
                            contact_commands=0, candidates=[dict(finger="r_gripper_finger_link",
                                                                 branches=[self.branch])])

    def verify(self):
        return verified_station_path(self.receipt, self.arm, self.limits, 114)

    def test_recovers_exact_dense_route_and_prefix_count(self):
        _, _, dense, done = self.verify()
        np.testing.assert_allclose(dense, [[.006] * 7, [.012] * 7])
        self.assertEqual(done, 20)

    def test_refuses_changed_station_and_sample_count(self):
        self.arm[0] = .001
        with self.assertRaises(Rejected):
            self.verify()
        self.arm[0] = 0.
        self.branch["samples"] = 1
        with self.assertRaises(Rejected):
            self.verify()

    def test_refuses_failed_or_nonunique_receipt(self):
        self.branch["first_failed_hypothesis"] = dict(index=20)
        with self.assertRaises(Rejected):
            self.verify()
        self.branch.pop("first_failed_hypothesis")
        self.receipt["candidates"][0]["branches"].append(dict(self.branch))
        with self.assertRaises(Rejected):
            self.verify()
