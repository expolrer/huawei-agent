import unittest

import numpy as np

from cherry_body_contact_trial29 import contact_cap, probe_stop_tick, read_gap_evidence, signed_upright_delta
from recovery import Rejected


class ContactTrialTest(unittest.TestCase):
    def test_short_contact_never_runs_past_cap(self):
        self.assertEqual(probe_stop_tick(None, 37), 37)
        self.assertEqual(probe_stop_tick(25, 37), 29)
        self.assertEqual(probe_stop_tick(35, 37), 37)

    def test_contact_cap_requires_verified_range(self):
        self.assertEqual(contact_cap({"checked_hypotheses": [{"contact_sample": 31}]}), 35)
        self.assertEqual(contact_cap({"checked_hypotheses": [{"contact_sample": 91}]}), 54)
        for data in ([], [{"contact_sample": 0}], [{"contact_sample": 100}]):
            with self.assertRaises(Rejected):
                contact_cap({"checked_hypotheses": data})

    def test_pose_audit_uses_signed_axis_instead_of_yaw(self):
        x, z = np.eye(3)[[0, 2]]
        raised = np.array([np.cos(.01), 0., np.sin(.01)])
        self.assertAlmostEqual(signed_upright_delta(x, raised, x, z), np.rad2deg(.01))
        self.assertAlmostEqual(signed_upright_delta(-x, -raised, x, z), np.rad2deg(.01))
        self.assertEqual(signed_upright_delta(x, np.array([0., 1., 0.]), x, z), 0.)

    def test_extension_only_uses_bounded_separation_after_no_contact(self):
        actual = dict(status="separated", gap_m=.00039)
        planned = dict(status="overlap", contacts=[dict(depth_m=.00074)])
        right = dict(physical_both=actual, planner=planned)
        report = dict(status="probe_completed_without_contact", contact_commands=0,
                      peak_geometry_audit=dict(sides=dict(right=right)))
        self.assertEqual(read_gap_evidence(report)["extra_ticks"], 8)
        actual["gap_m"] = .0007
        with self.assertRaises(Rejected):
            read_gap_evidence(report)
