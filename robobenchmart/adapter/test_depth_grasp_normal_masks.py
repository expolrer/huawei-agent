import io
import unittest
from unittest.mock import patch

import numpy as np

from audit_depth_grasp_normal_masks import draw, metrics


class NormalMasksTest(unittest.TestCase):
    def sensor_frames(self):
        data = {"stamp_s":np.array([0.,.05])}
        for side in ("head","wrist"):
            data[side+"_depth_raw_mm"] = np.zeros((2,8,8),np.uint16)
            data[side+"_cam2world_gl"] = np.tile(np.eye(4),(2,1,1))
            data[side+"_intrinsic_cv"] = np.tile(np.eye(3),(2,1,1))
        f = io.BytesIO()
        np.savez(f,**data)
        f.seek(0)
        return f

    def draw(self, track):
        return draw(self.sensor_frames(),track,np.eye(4),dict(diameter_m=.07,height_m=.22))

    def test_missing_frames_do_not_silently_truncate(self):
        with self.assertRaises(ValueError):
            self.draw([("lost",None,((),()))])

    def test_missing_observation_does_not_make_a_silhouette(self):
        masks = self.draw([("lost",None,((),()))]*2)
        self.assertTrue(all(not m.any() for m in masks.values()))

    def test_projection_only_repairs_empty_head(self):
        full = np.ones((8,8),np.uint8)
        blank = np.zeros_like(full)
        patch_mask = blank.copy()
        patch_mask[3:6,3:6] = 1
        track = [("observed",[0,.06,.035],((),()))]*2
        with patch("audit_depth_grasp_normal_masks.visible_mask",side_effect=[full,blank,full,full]):
            with patch("audit_depth_grasp_normal_masks.projection",return_value=patch_mask) as project:
                masks = self.draw(track)
        project.assert_called_once()
        np.testing.assert_array_equal(masks["head"],np.stack([full,patch_mask]))
        np.testing.assert_array_equal(masks["head_unrepaired"],np.stack([full,blank]))

    def test_empty_and_wrong_masks_are_counted_separately(self):
        rows = [{"predicted":0,"visible":12,"iou":0.,"intersection":0},
                {"predicted":5,"visible":12,"iou":0.,"intersection":0},
                {"predicted":5,"visible":0,"iou":0.,"intersection":0}]
        result = metrics(rows)
        self.assertEqual((result["visible"],result["empty_on_visible"],result["nonempty_disjoint"],
                          result["predicted_when_invisible"]),(2,1,1,1))
