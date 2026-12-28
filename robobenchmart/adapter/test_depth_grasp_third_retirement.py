import unittest
from unittest.mock import patch

from queue_depth_grasp_second_retirement import EXPANDED, EXPANDED_QUEUE, NEW_CONTEXTS, OUT, stage_expanded, verify_new_suffixes


class ThirdRetirementTest(unittest.TestCase):
    def test_only_continuously_verified_successor_pairs_can_be_added(self):
        def rows(key):
            sku,level,column=key
            return [dict(job=dict(sku=sku,level=level,column=column,row=i,split="train")) for i in (2,3)]

        receipt=dict(attempted=3,verified=2,promoted=False)
        first,second,third=map(rows,NEW_CONTEXTS)
        verify_new_suffixes(receipt,first+third,NEW_CONTEXTS)
        for invalid in (first[:1]+third,first+first,first[1:]+first[:1]+third,first+rows(("other",4,5))):
            with self.assertRaises(ValueError):
                verify_new_suffixes(receipt,invalid,NEW_CONTEXTS)
        with self.assertRaisesRegex(ValueError,"roster order"):
            verify_new_suffixes(receipt,third+first,NEW_CONTEXTS)
        with self.assertRaisesRegex(ValueError,"planned successor coverage"):
            verify_new_suffixes(dict(receipt,attempted=2),first+second,NEW_CONTEXTS)

    @patch("queue_depth_grasp_joint_velocity.stage_pipeline")
    def test_isolated_expansion_leaves_frozen_sources_in_place(self, stage):
        stage_expanded("approved bundle")
        _,out,queue,parent,script,helpers,overlay,_=stage.call_args.args
        self.assertEqual((out,queue,parent),(EXPANDED,EXPANDED_QUEUE,OUT))
        self.assertIn(parent,queue)
        self.assertEqual(queue[-1].name,"depth_grasp_pilot50_approach_launch_dit_v01")
        self.assertEqual((script,*helpers,*overlay),("queue_depth_grasp_second_retirement.py","capture_depth_grasp_next_rows.py"))
