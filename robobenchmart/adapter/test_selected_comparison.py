import json
from pathlib import Path
import tempfile
import unittest

from evaluate_selected_comparison import designated_success, check_masks, complete_result_rows
from evaluate_oracle_check10 import summarize


class ComparisonTests(unittest.TestCase):
    def test_full_target_success_without_positive_lift(self):
        row = dict(seed=1, success=True, environment_success=True, body_lock_valid=True,
                   is_obj_placed=True,grounded_target_grasped=True,grounded_target_placed=True,
                   grounded_target_released=True,verified_full_success=False)
        self.assertTrue(designated_success(row))
        self.assertEqual(summarize([row],[1])['designated_grasp_and_place_successes'],1)

    def test_grasp_or_wrong_instance_not_full_success(self):
        self.assertFalse(designated_success(dict(grounded_target_grasped=True)))
        self.assertFalse(designated_success(dict(success=True,environment_success=True,is_obj_placed=True)))

    def test_mask_audit_identity_and_terminal_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); p=root/'seed_000001_oracle_target_audit.jsonl'
            p.write_text('\n'.join(json.dumps(dict(step=i,selected=dict(iou=1 if i else None))) for i in range(3)))
            self.assertEqual(check_masks(root,dict(seed=1,steps=2))['frames'],3)
            p.write_text(json.dumps(dict(step=0,selected=dict(iou=.5))))
            with self.assertRaises(ValueError): check_masks(root,dict(seed=1,steps=0))

    def test_infrastructure_failure_is_not_policy_failure(self):
        stats=summarize([dict(seed=1,status='exception',error='I/O')],[1])
        self.assertEqual(stats['completed'],0)
        self.assertEqual(len(stats['infrastructure_errors']),1)

    def test_duplicate_seeds_refused(self):
        with self.assertRaises(ValueError): summarize([dict(seed=1),dict(seed=1)],[1])

    def test_partial_concurrent_result_is_not_read(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'results_oracle.jsonl').write_text('{"seed":1}\n{"seed":')
            self.assertEqual(complete_result_rows(root),[dict(seed=1)])


if __name__=='__main__':unittest.main()
