import unittest

import numpy as np

from cherry_end_depth_guard import FALLBACK_OFFSETS, inspect_end_interval, metric_end_score, verified_shift_samples


class CherryEndDepthGuardTest(unittest.TestCase):
    def test_range_bin_preserves_positive_quantization_and_rejects_far_cap(self):
        observed = np.full(96, .18)
        predicted = observed + np.linspace(.00004, .00098, len(observed))
        self.assertEqual(metric_end_score(observed, predicted)["status"], "bin_compatible")
        self.assertEqual(metric_end_score(observed, predicted + .0018)["status"], "bin_incompatible")
        self.assertEqual(metric_end_score(observed, predicted - .0018)["status"], "bin_incompatible")

    def test_missing_static_reference_does_not_create_an_interval(self):
        row = inspect_end_interval(None, None, None, None, .033, .115, {"deck": {"passed": False}})
        self.assertEqual(row["status"], "depth_interval_unqualified")
        self.assertNotIn("compatible_shelf_x_m", row)

    def test_missing_rays_cannot_disqualify_a_pose(self):
        depth = np.full(100, .3)
        predicted = depth.copy()
        predicted[:14] = np.nan
        self.assertEqual(metric_end_score(depth, predicted)["status"], "insufficient_rays")

    def test_live_sample_grid_keeps_the_widened_union(self):
        before = dict(status="archive_depth_interval", compatible_shelf_x_m=[-.00025, .00035])
        after = dict(status="archive_depth_interval", compatible_shelf_x_m=[-.00015, .00025])
        samples, report = verified_shift_samples(before, after)
        self.assertEqual(report["status"], "live_depth_samples")
        self.assertAlmostEqual(min(samples), -.0004)
        self.assertAlmostEqual(max(samples), .0005)
        self.assertIn(0., samples)
        self.assertLessEqual(np.max(np.diff(sorted(samples))), .000150001)

    def test_shift_grid_falls_back_for_disagreement_or_missing_coverage(self):
        before = dict(status="archive_depth_interval", compatible_shelf_x_m=[-.00025, .00035])
        after = dict(status="archive_depth_interval", compatible_shelf_x_m=[.00055, .00075])
        self.assertEqual(verified_shift_samples(before, after)[0], FALLBACK_OFFSETS)
        after = dict(before, missing_coverage_grid_m=[.0001])
        self.assertEqual(verified_shift_samples(before, after)[0], FALLBACK_OFFSETS)
