import unittest

import numpy as np

from cherry_new_contact_view29 import clearance_stages, view_candidate


class NewContactViewTest(unittest.TestCase):
    def test_bounded_translation_reports_predictive_parallax(self):
        k = np.array([[80., 0., 64.], [0., 80., 64.], [0., 0., 1.]])
        point = np.array([0., 0., .20])
        result = view_candidate(np.eye(4), k, (128, 128), point, np.array([.06, 0., 0.]))
        self.assertGreater(result["angle_deg"], 15.)
        self.assertIsNone(view_candidate(np.eye(4), k, (128, 128), point, np.array([.18, 0., 0.])))
        self.assertIsNone(view_candidate(np.eye(4), k, (128, 128), point, np.array([0., 0., .21])))

    def test_clearance_path_retreats_before_moving_across(self):
        delta = [.070, -.065, .025]
        stages = clearance_stages(delta)
        np.testing.assert_allclose(stages[0], [0., -.065, 0.])
        np.testing.assert_allclose(np.sum(stages, axis=0), delta)
