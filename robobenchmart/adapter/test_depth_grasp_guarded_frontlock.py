import unittest
from unittest.mock import patch

from depth_grasp_frontlock_admission import SlotEnvelope
from depth_grasp_guarded_frontlock import GuardedFrontLock


class AcquisitionTest(unittest.TestCase):
    def test_rejected_measurement_does_not_poison_next_prior(self):
        with patch("depth_grasp_guarded_frontlock.NormalFrontLock") as tracker:
            first, second = unittest.mock.Mock(), unittest.mock.Mock()
            tracker.side_effect = [first, second]
            first.observe.return_value = "observed", [0,.105,.03], ([0],[1])
            second.observe.side_effect = [
                ("observed", [0,.045,.03], ([0],[1])),
                ("observed", [0,-.060,.03], ([0],[1])),
                ("lost", None, ()),
            ]
            guard = GuardedFrontLock(SlotEnvelope(.06,.015), .18, 0)
            self.assertEqual(guard.observe(None,None,None,None),
                             ("inconsistent_with_unretired_front",None,()))
            self.assertEqual(guard.observe(None,None,None,None)[0], "observed")
            # Carrying outwards must not reset identity on leaving the admission band.
            self.assertEqual(guard.observe(None,None,None,None,precontact=False)[1][1], -.060)
            self.assertEqual(guard.observe(None,None,None,None)[0], "lost")
            self.assertEqual(tracker.call_count, 2)

    def test_precontact_drift_invalidates_an_existing_lock(self):
        with patch("depth_grasp_guarded_frontlock.NormalFrontLock") as tracker:
            tracker.return_value.observe.side_effect = [
                ("observed", [0,y,.03], ([0],[1])) for y in (.045,.056,.067,.045)
            ]
            guard = GuardedFrontLock(SlotEnvelope(.06,.015), .18, 0)
            self.assertEqual(guard.observe(None,None,None,None)[0], "observed")
            self.assertEqual(guard.observe(None,None,None,None)[0], "observed")
            self.assertEqual(guard.observe(None,None,None,None), ("precontact_identity_lost",None,()))
            self.assertEqual(guard.observe(None,None,None,None,precontact=False),
                             ("precontact_identity_lost",None,()))
            self.assertEqual(tracker.return_value.observe.call_count, 3)

    def test_cross_column_candidate_is_never_admitted(self):
        with patch("depth_grasp_guarded_frontlock.NormalFrontLock") as tracker:
            tracker.return_value.observe.return_value = "observed", [.035,.045,.03], ([0],[1])
            guard = GuardedFrontLock(SlotEnvelope(.06,.015), .18, 0)
            self.assertEqual(guard.observe(None,None,None,None), ("outside_target_column",None,()))

    def test_unknown_inventory_produces_no_measurement(self):
        with patch("depth_grasp_guarded_frontlock.NormalFrontLock") as tracker:
            guard = GuardedFrontLock(SlotEnvelope(.06,.015), .18, None)
            self.assertEqual(guard.observe(None,None,None,None), ("unverified_inventory",None,()))
            tracker.return_value.observe.assert_not_called()
