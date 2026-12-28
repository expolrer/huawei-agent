import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from depth_grasp_return_pairing import first_retirement_match, read_first_retirement, read_reference


class PairedReturnEvidenceTest(unittest.TestCase):
    def test_dynamics_reference_can_require_exact_early_corrective_view(self):
        lanes=[[dict(level=2,column=c,sku=str(c))] for c in range(36)]
        rows=[dict(lane[0],learned_full_pass=False) for lane in lanes]
        flags=dict(maximum_base_rotation_deg=1.)
        protocol=dict(protocol="full_combined_scene_corrective_relative_dit_v1",
                      checkpoint_sha256="same-weight",rebuilt_provenance_sha256="same-scene",
                      aligned_training_view_sha256="same-opening",corrective_training_view_sha256="early",
                      all_fixed_stock_columns=True,lanes=lanes,**flags)
        root=Path("/unused")
        terminal=dict(columns=36,promoted=False)
        with patch("depth_grasp_return_pairing.digest",return_value="digest"):
            for view in (None,"different"):
                with patch("depth_grasp_return_pairing.load",side_effect=(protocol,rows,terminal)):
                    with self.assertRaisesRegex(ValueError,"identical complete"):
                        read_reference(root,lanes,"same-weight","same-scene","same-opening",flags,corrective_sha=view)
            with patch("depth_grasp_return_pairing.load",side_effect=(protocol,rows,terminal)):
                detail,_=read_reference(root,lanes,"same-weight","same-scene","same-opening",flags,corrective_sha="early")
                self.assertEqual(detail,rows)

    def test_visual_or_executed_difference_excludes_a_pair(self):
        front = dict(initial={"camera":"a"},steps=[{"command_arm":[0]*7}],future_peaks={"rear":[0.,0.]})
        self.assertTrue(first_retirement_match(front,copy.deepcopy(front)))
        self.assertFalse(first_retirement_match(front,dict(front,initial={"camera":"b"})))
        self.assertFalse(first_retirement_match(front,dict(front,steps=[{"command_arm":[.001]*7}])))
        self.assertFalse(first_retirement_match(front,None))

    def test_partial_retirement_checks_actual_hold_and_future_stock(self):
        lane=[{"actor":x} for x in ("front","middle","rear")]
        flags=dict(maximum_future_translation_m=.002,maximum_future_rotation_deg=2.)
        row=dict(actor="front",row=1,retired_after_verified_exit=True,held_clear=True,error=None,
                 initial_fingerprint={"camera":"a"},trace="row1.json",steps=6,
                 future_pose_peaks_m_deg={"middle":[0.,0.],"rear":[.0005,.5]})
        trial=dict(reset_after_start=False,rows=[row])
        event=dict(held=True,clearance_m=.04,target_neighbor_contact=False)
        frames=[dict(completed_guard_step=True,event=event,contacts=[]) for _ in range(6)]
        with patch("depth_grasp_return_pairing.load",return_value=dict(preparation=[],steps=frames)):
            self.assertIsNotNone(read_first_retirement(Path("/record"),trial,lane,flags))
            row["future_pose_peaks_m_deg"]["rear"]=[.0021,0.]
            with self.assertRaisesRegex(ValueError,"future targets"):
                read_first_retirement(Path("/record"),trial,lane,flags)
