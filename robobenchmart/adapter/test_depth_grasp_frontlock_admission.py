import unittest
from depth_grasp_frontlock_admission import SlotEnvelope,cold_start_contrast


class AdmissionTests(unittest.TestCase):
    def test_absence_is_not_a_handoff(self):
        s=SlotEnvelope(.076,.025)
        for count in [None,True,-1,3]:
            self.assertEqual(s.admit(.139,count),"unverified_inventory")
        self.assertEqual(s.admit(.139,0),"inconsistent_with_unretired_front")
        self.assertEqual(s.admit(.139,1),"depth_consistent")
        self.assertEqual(s.admit(.215,1),"inconsistent_with_unretired_front")

    def test_stale_context_does_not_accept_visible_deeper_bottle(self):
        frame=dict(state="observed",fit_xy_radius_m=[0,.19,.033])
        r=cold_start_contrast([frame],SlotEnvelope(.066,.025))
        self.assertNotEqual(r["full_slot_no_prior_exit"],"depth_consistent")
        self.assertNotEqual(r["unknown_inventory"],"depth_consistent")

    def test_invalid_measurement_or_uncommissioned_geometry(self):
        s=SlotEnvelope(.066,.025)
        self.assertEqual(s.admit(float("nan"),0),"no_measurement")
        with self.assertRaises(ValueError):
            SlotEnvelope(0.,.025)
