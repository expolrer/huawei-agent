import unittest

import numpy as np

from probe_depth_grasp_stopped_observation import ObservationRejected, run_open_probe


class ObservationProbeTest(unittest.TestCase):
    def run_probe(self, statuses, track=True, fail_tick=None):
        q = np.zeros(7)
        ticks = []
        report = {}
        stream = iter(statuses)

        def tick(goal):
            if fail_tick is not None and len(ticks) == fail_tick:
                raise ObservationRejected("Physical preflight rejected")
            ticks.append(goal.copy())
            if track:
                q[:] = goal

        start = q.copy()
        goal = q.copy()
        goal[0] = .004
        try:
            run_open_probe([goal, goal], start, lambda: q.copy(),
                           lambda: dict(zip(("lock_status", "grasp_band_status"), next(stream))),
                           tick, report)
        except ObservationRejected:
            return report, len(ticks)
        return report, len(ticks)

    def test_success_needs_three_post_arrival_stable_frames(self):
        report, ticks = self.run_probe([("observed", "candidate_only")] * 6)
        self.assertTrue(report["accepted"])
        self.assertEqual(ticks, 5)

    def test_lost_identity_does_not_issue_another_step(self):
        report, ticks = self.run_probe([("observed", "grasp_band_unobserved"), ("lost", "unknown")])
        self.assertFalse(report["accepted"])
        self.assertEqual(ticks, 1)

    def test_collision_precheck_stops_before_motion(self):
        report, ticks = self.run_probe([("observed", "candidate_only")], fail_tick=0)
        self.assertFalse(report["accepted"])
        self.assertEqual(ticks, 0)

    def test_a_timer_does_not_certify_a_poorly_tracked_stop(self):
        report, ticks = self.run_probe([("observed", "candidate_only")] * 30, track=False)
        self.assertFalse(report["accepted"])
        self.assertEqual(ticks, 26)
