import unittest

import cv2
import numpy as np

from rgb_tracking_guard import motion_proposal, overlap, positive_points


class RGBTrackingTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(42)
        rgb = np.full((128, 128, 3), 30, dtype=np.uint8)
        rgb[45:75, 45:70] = rng.integers(40, 220, (30, 25, 3), dtype=np.uint8)
        mask = np.zeros((128, 128), dtype=np.uint8)
        mask[45:75, 45:70] = 1
        return rgb, mask

    def test_static_object_cannot_be_erased_by_empty_tracker(self):
        rgb, mask = self.fixture()
        result = motion_proposal(rgb, mask, rgb)
        self.assertLess(result["photometric_error"], 0.01)
        self.assertGreater(overlap(result["mask"], mask), 0.95)

    def test_motion_is_from_rgb_without_simulator_truth(self):
        rgb, mask = self.fixture()
        matrix = np.array([[1, 0, 2], [0, 1, 1]], dtype=np.float32)
        current = cv2.warpAffine(rgb, matrix, (128, 128), borderValue=(30, 30, 30))
        expected = cv2.warpAffine(mask, matrix, (128, 128), flags=cv2.INTER_NEAREST)
        result = motion_proposal(rgb, mask, current)
        self.assertGreater(overlap(result["mask"], expected), 0.8)

    def test_empty_mask_is_not_hallucinated(self):
        rgb, mask = self.fixture()
        self.assertIsNone(motion_proposal(rgb, mask * 0, rgb))
        self.assertIsNone(positive_points(mask * 0))

    def test_prompt_points_stay_inside_predicted_foreground(self):
        _, mask = self.fixture()
        for x, y in positive_points(mask):
            self.assertEqual(mask[y, x], 1)


if __name__ == "__main__":
    unittest.main()
