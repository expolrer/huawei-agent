from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from depth_grasp_corrective_view import read_supplemental_views
from train_depth_grasp_rebuilt_dit import DepthDiT, OBSERVED_RELATIVE, PROTOCOL, RebuiltDiTPolicy


def record(ident, file=None):
    return dict(job=dict(id=ident),file=file or f"examples/{ident}.npz")


class CombinedCorrectionsTest(unittest.TestCase):
    @patch("depth_grasp_corrective_view.read_corrective",return_value=([record(44)],"pose-view"))
    @patch("capture_depth_grasp_next_rows.read_view",return_value=([record(41),record(42)],"next-view"))
    def test_new_pose_replay_appends_without_reordering_existing_views(self, next_view, pose_view):
        base=[record(2),record(1)]
        recovery=[record(15),record(14)]
        held=[record(30)]
        root=Path("scene")
        next_path,pose_path=Path("next"),Path("pose")
        args=(root,base,held,recovery)
        options=dict(next_root=next_path,pose_root=pose_path)
        suffix,next_sha,pose,pose_sha=read_supplemental_views(*args,**options)
        self.assertEqual([r["job"]["id"] for r in base+recovery+suffix+pose],[2,1,15,14,41,42,44])
        self.assertEqual((next_sha,pose_sha),("next-view","pose-view"))
        next_view.assert_called_once_with(root,next_path)
        pose_view.assert_called_once_with(root,base,held,pose_path,pose=True)

        for colliding in (record(42),record(45,"examples/sub/../42.npz"),record(30)):
            pose_view.return_value=([colliding],"pose-view")
            with self.subTest(pose=colliding),self.assertRaisesRegex(ValueError,"overlaps"):
                read_supplemental_views(*args,**options)
        next_view.return_value=([record(46,"examples/sub/../14.npz")],"next-view")
        with self.assertRaisesRegex(ValueError,"reused an existing example"):
            read_supplemental_views(*args,**options)

    def test_loader_requires_both_verified_views_and_actual_checkpoint_order(self):
        kwargs=dict(expected_view="aligned",expected_corrective_view="early",expected_late_corrective_view="late",
                    expected_next_row_view="next-view",expected_pose_view="pose-view")
        args=(Path("candidate.pt"),"cpu","scene-hash")
        with self.assertRaisesRegex(ValueError,"replay-verified ordered cohort"):
            RebuiltDiTPolicy(*args,**kwargs)
        train=[record(i) for i in (2,1,14,41,42,44)]
        held=[record(30)]
        blob=dict(protocol=PROTOCOL,fully_trained=True,rebuilt_manifest_sha256="scene-hash",
                  aligned_training_view_sha256="aligned",corrective_training_view_sha256="early",
                  late_corrective_training_view_sha256="late",next_row_training_view_sha256="next-view",
                  pose_corrective_view_sha256="pose-view",action_encoding=OBSERVED_RELATIVE,
                  training_episode_ids=[2,1,14,41,42,44],validation_episode_ids=[30],
                  model=DepthDiT(state_size=17).state_dict(),normalizer=dict(state_mean=torch.zeros(17),
                      state_std=torch.ones(17),action_mean=torch.zeros(8),action_std=torch.ones(8)))
        with patch("train_depth_grasp_rebuilt_dit.torch.load",return_value=blob):
            loaded=RebuiltDiTPolicy(*args,**kwargs,expected_cohort=(train,held))
            self.assertEqual(loaded.action_encoding,OBSERVED_RELATIVE)
            for wrong in ((train[:-1],held),(train[:3]+[train[4],train[3],train[5]],held),(train,[record(31)])):
                with self.subTest(cohort=wrong),self.assertRaisesRegex(ValueError,"ordered training or held-out"):
                    RebuiltDiTPolicy(*args,**kwargs,expected_cohort=wrong)
            blob["pose_corrective_view_sha256"]="replaced"
            with self.assertRaisesRegex(ValueError,"exact rebuilt scene"):
                RebuiltDiTPolicy(*args,**kwargs,expected_cohort=(train,held))
