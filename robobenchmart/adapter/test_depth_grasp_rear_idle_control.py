import unittest

from depth_grasp_rear_idle_control import verdict


class RearIdleControlTest(unittest.TestCase):
    def setUp(self):
        self.case=dict(ticks=120)
        self.result=dict(matched_start=True,executed_ticks=120,error=None,forbidden_contacts=[],
                         contacts=dict(max_robot_stock_impulse_ns=0.,max_robot_fixture_impulse_ns=0.),
                         first_crossing=None)

    def test_distinguishes_no_crossing_and_control_reproduction(self):
        self.assertEqual(verdict(self.result,self.case),"stationary_crossing_not_reproduced")
        self.result["first_crossing"]=dict(control_step=119)
        self.assertEqual(verdict(self.result,self.case),"stationary_rear_guard_crossing")
        self.result["first_crossing"]["control_step"]=121
        with self.assertRaises(ValueError):
            verdict(self.result,self.case)

    def test_unmatched_start_or_robot_impulse_is_not_control_evidence(self):
        self.assertEqual(verdict(dict(matched_start=False),self.case),"unmatched_initial_state")
        self.result["first_crossing"]=dict(control_step=119)
        self.result["contacts"]["max_robot_fixture_impulse_ns"]=.02
        self.assertEqual(verdict(self.result,self.case),"inconclusive_control")
