import unittest

import numpy as np

from audit_depth_grasp_visual_entry_visibility import ray_status


class VisualEntryVisibilityTest(unittest.TestCase):
    def test_surface_and_occlusion_do_not_prove_collision_or_free_space(self):
        depth=np.array([[0,500,0],[500,500,0],[0,500,0]],dtype=np.uint16)
        intr=np.array([[10,0,1],[0,10,1],[0,0,1]])
        points=np.array([[0,0,-.4],[0,0,-.499],[0,0,-.6],[.04,0,-.4],[0,.2,-.4],[0,0,.4]])
        got=ray_status(points,depth,intr,np.eye(4))
        self.assertEqual(got.tolist(),["free_ray","surface_or_occluded","surface_or_occluded",
                                       "missing_depth","out_of_view","out_of_view"])
