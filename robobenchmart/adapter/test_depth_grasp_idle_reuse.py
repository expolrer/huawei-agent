import unittest

from audit_depth_grasp_idle_reuse import compare_one


class ArchivedIdleControlTest(unittest.TestCase):
    def test_exact_start_is_not_a_substitute_for_matched_physics_duration(self):
        start=dict(arm=[.2],stock=[.4])
        idle=dict(initial=start,error=None,first_idle_absolute_limit=None,
                  contacts=dict(total_substeps=300,max_robot_stock_impulse_ns=0.,max_robot_fixture_impulse_ns=0.))
        archive=dict(comparable=True,active=dict(initial=start),idle=idle,expected_initial_fingerprint=start)
        self.assertEqual(compare_one(start,301,archive)["status"],"archived_window_too_short")
        self.assertEqual(compare_one(start,300,archive)["status"],"stationary_not_crossed_by_failure_time")
        self.assertEqual(compare_one(dict(arm=[.3],stock=[.4]),200,archive)["status"],"different_initial_state")
        idle["first_idle_absolute_limit"]=280
        self.assertEqual(compare_one(start,300,archive)["status"],"stationary_crossing_by_failure_time")
        self.assertEqual(compare_one(start,279,archive)["status"],"stationary_not_crossed_by_failure_time")
        idle["contacts"]["max_robot_stock_impulse_ns"]=.002
        with self.assertRaisesRegex(ValueError,"valid stationary comparison"):
            compare_one(start,300,archive)
