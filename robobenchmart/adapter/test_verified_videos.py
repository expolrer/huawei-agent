import unittest

import numpy as np

from verified_video_metrics import mask_box, tracking_verdict, verified_success
from evaluate_remaining_then_resume import resume_gate


class VerifiedVideosTests(unittest.TestCase):
    def row(self, iou=0.8, precision=0.9, area=40):
        return {"initialization_failed": False,
                "grounded_instance": {"iou": iou, "precision": precision, "target_area": area}}

    def test_correct_tracking(self):
        self.assertTrue(tracking_verdict([self.row(), self.row(0.3, 0.7)])["passed"])

    def test_visible_wrong_mask_rejected(self):
        self.assertFalse(tracking_verdict([self.row(), self.row(0, 0)])["passed"])

    def test_occlusion_is_not_fabricated_as_detection(self):
        self.assertTrue(tracking_verdict([self.row(), self.row(0, 0, 0)])["passed"])

    def test_bad_initial_target_rejected(self):
        self.assertFalse(tracking_verdict([self.row(0.3)])["passed"])

    def test_missing_audit_rejected(self):
        self.assertFalse(tracking_verdict([])["passed"])

    def test_mask_box_is_current_not_initial_box(self):
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[2:5, 3:6] = 1
        self.assertEqual(mask_box(mask), [3, 2, 6, 5])

    def test_full_success_needs_grasp_release_and_placement(self):
        result = {key: True for key in ("success", "environment_success", "body_lock_valid",
                  "is_obj_placed", "grounded_target_grasped", "grounded_target_lifted",
                  "grounded_target_placed", "grounded_target_released")}
        result["tracking_verdict"] = {"passed": True}
        self.assertTrue(verified_success(result))
        for key in tuple(result):
            if key == "tracking_verdict":
                continue
            wrong = dict(result)
            wrong[key] = False
            self.assertFalse(verified_success(wrong))

    def stage_examples(self):
        return {item: {"item": item, "mode": "auto", "verified_grasp_stage": True,
                      "result": {"verified_grasp_stage": True,
                                 "stage_tracking_verdict": {"passed": True},
                                 "stage_evidence": {"body_lock_valid_at_event": True}}}
                for item in ("nivea", "slam", "fanta")}

    def test_user_approved_stage_success_can_resume(self):
        self.assertTrue(resume_gate(self.stage_examples()))

    def test_human_rejection_overrides_stage_flag(self):
        examples = self.stage_examples()
        examples["slam"]["human_review"] = {"accepted": False, "reason": "slipped/dropped"}
        self.assertFalse(resume_gate(examples, ["slam"]))

    def test_oracle_does_not_trigger_automatic_resume(self):
        examples = self.stage_examples()
        examples["slam"]["mode"] = "oracle"
        self.assertFalse(resume_gate(examples))

    def test_oracle_requires_item_specific_user_authorization(self):
        examples = self.stage_examples()
        examples["slam"]["mode"] = "oracle"
        self.assertTrue(resume_gate(examples, ["slam"]))
        self.assertFalse(resume_gate(examples, ["nivea"]))
        examples["slam"]["result"]["stage_tracking_verdict"]["passed"] = False
        self.assertFalse(resume_gate(examples, ["slam"]))

    def test_missing_or_mislabeled_item_blocks_resume(self):
        examples = self.stage_examples()
        examples.pop("slam")
        self.assertFalse(resume_gate(examples))
        examples["slam"] = examples["fanta"]
        self.assertFalse(resume_gate(examples))


if __name__ == "__main__":
    unittest.main()
