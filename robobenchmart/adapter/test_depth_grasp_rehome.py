import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from depth_grasp_rehome import checked_waypoints, direct_return_path, timed_plan
from depth_grasp_retime import envelope


class ReturnPathTest(unittest.TestCase):
    def test_direct_path_has_bounded_dynamics_and_checks_between_steps(self):
        home = np.zeros(7)
        start = np.array([2.42, 0., -.4, 0., 0., -.5, .2])
        path = direct_return_path(start, home, 20)
        self.assertLessEqual(len(path), 240)
        np.testing.assert_array_equal(path[-1], home)
        speed, acceleration = envelope(path, start, 20)
        self.assertLessEqual(speed, .9)
        self.assertLessEqual(acceleration, 2.5)
        probes = checked_waypoints(path, start)
        np.testing.assert_array_equal(probes[0], start)
        np.testing.assert_allclose(probes[1], (start + path[0]) / 2.)
        np.testing.assert_array_equal(probes[2::2], path)
        self.assertEqual(len(probes), 2 * len(path) + 1)

    def test_timed_plan_marks_failing_stage_and_clears_alarm(self):
        def exhausted():
            raise TimeoutError("expired")

        audit = []
        sim = SimpleNamespace(PlanningBudget=TimeoutError, Rejected=ValueError)
        with (patch.dict(sys.modules, {"collect_depth_grasp_pilot": sim}),
              patch("depth_grasp_rehome.signal.alarm", create=True) as alarm):
            with self.assertRaisesRegex(ValueError, "rrt_joint_solve"):
                timed_plan("rrt_joint_solve", 25, audit, exhausted)
            self.assertEqual([args[0] for args, _ in alarm.call_args_list], [25, 0])
        self.assertEqual(audit[0]["status"], "timeout")
        self.assertGreaterEqual(audit[0]["elapsed_s"], 0.)
