import unittest

import numpy as np

from audit_training_masks import check_mask, check_target


class TrainingMaskAuditTests(unittest.TestCase):
    def metadata(self):
        return {"seed": 4, "instance_id": 215,
                "target_actor": "[ENV#0]_food.HYGIENE.NiveaBodyMilk:0:3:0:0",
                "head_camera": "left_base_camera_link", "wrist_camera": "fetch_hand"}

    def test_exact_instance_and_sku(self):
        check_target("nivea", self.metadata(), 215, 4, "PickToBasketContNiveaEnv")

    def test_different_instance_rejected(self):
        with self.assertRaises(ValueError):
            check_target("nivea", self.metadata(), 216, 4, "PickToBasketContNiveaEnv")

    def test_wrong_sku_rejected(self):
        data = self.metadata()
        data["target_actor"] = "[ENV#0]_food.CEREALS.NestleHoneyStars:0:3:0:0"
        with self.assertRaises(ValueError):
            check_target("nivea", data, 215, 4, "PickToBasketContNiveaEnv")

    def test_wrong_task_rejected(self):
        with self.assertRaises(ValueError):
            check_target("nivea", self.metadata(), 215, 4, "PickToBasketContFantaEnv")

    def test_occlusion_frames_are_allowed(self):
        mask = np.zeros((3, 4, 4), dtype=np.uint8)
        mask[0, 1, 1] = 1
        self.assertEqual(check_mask(mask).tolist(), [1, 0, 0])

    def test_all_empty_rejected(self):
        with self.assertRaises(ValueError):
            check_mask(np.zeros((3, 4, 4), dtype=np.uint8))

    def test_nonbinary_rejected(self):
        with self.assertRaises(ValueError):
            check_mask(np.full((3, 4, 4), 2, dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
