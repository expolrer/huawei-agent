import unittest

import numpy as np

from audit_depth_grasp_first_command import command_stats


class FirstCommandAuditTest(unittest.TestCase):
    def test_seed_variance_does_not_count_as_systematic_bias(self):
        target = np.zeros(8)
        values = np.array([[.1] * 8, [-.1] * 8])
        summary = command_stats(values, target, target)
        self.assertAlmostEqual(summary["seed_sd_arm_rad"], .1)
        self.assertEqual(summary["noise_average_bias_arm_mae_rad"], 0.)
        self.assertEqual(summary["samples_over_20hz_arm_delta_limit"], 1.)

    def test_repeated_same_direction_counts_as_bias_not_variance(self):
        target = np.zeros(8)
        values = np.full((8, 8), .02)
        summary = command_stats(values, target, target)
        self.assertAlmostEqual(summary["noise_average_bias_arm_mae_rad"], .02)
        self.assertAlmostEqual(summary["seed_sd_arm_rad"], 0.)
        self.assertEqual(summary["samples_over_20hz_arm_delta_limit"], 0.)
        with self.assertRaises(ValueError):
            command_stats(np.array([[float("nan")] * 8] * 2), target, target)
