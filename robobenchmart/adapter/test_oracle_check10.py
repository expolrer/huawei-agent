import unittest
from evaluate_oracle_check10 import summarize


class SummaryTests(unittest.TestCase):
    def test_downward_transfer_is_not_falsely_failed_by_lift_metric(self):
        row=dict(seed=1,status='completed',success=True,environment_success=True,
                 body_lock_valid=True,is_obj_placed=True,grounded_target_grasped=True,
                 grounded_target_placed=True,grounded_target_released=True,
                 grounded_target_lifted=False,verified_full_success=False)
        stats=summarize([row],[1])
        self.assertEqual(stats['designated_grasp_and_place_successes'],1)
        self.assertEqual(stats['legacy_positive_lift_strict_successes'],0)

    def test_exception_not_counted_as_normal_policy_failure(self):
        stats=summarize([dict(seed=1,status='exception',error='IO failure')],[1,2])
        self.assertEqual(stats['completed'],0)
        self.assertEqual(len(stats['infrastructure_errors']),1)

    def test_seed_identity(self):
        for rows in [[dict(seed=3)],[dict(seed=1),dict(seed=1)]]:
            with self.assertRaises(ValueError):summarize(rows,[1,2])


if __name__=='__main__':unittest.main()
