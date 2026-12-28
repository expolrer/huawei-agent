import unittest

import numpy as np

from depth_grasp_frontlock import rays
from depth_grasp_cross_view import projection
from audit_depth_grasp_close_boundary import boundary
from audit_depth_grasp_finger_cue import swap_opening


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.k=np.array([[100.,0,5.],[0,100.,4.],[0,0,1.]])
        self.r=rays((9,11),self.k)
        self.s=np.full((9,11),1000,np.uint16)
        self.m=np.zeros_like(self.s,np.uint8)
        self.m[2:5,3:6]=1
        self.eye=np.eye(4)

    def run_proj(self,depth=None,sp=None,tp=None):
        return projection(self.s,self.m,self.r,self.s if depth is None else depth,self.k,
                          self.eye if sp is None else sp,self.eye if tp is None else tp)

    def test_identity_and_shift(self):
        np.testing.assert_array_equal(self.run_proj(),self.m)
        pose=self.eye.copy()
        pose[0,3]=.01
        np.testing.assert_array_equal(self.run_proj(sp=pose),np.roll(self.m,1,axis=1))

    def test_foreground_occlusion_and_holes_not_painted(self):
        for d in (0,994,1006,4000):
            self.assertFalse(self.run_proj(np.full_like(self.s,d)).any())
        d=self.s.copy()
        d[3,4]=0
        self.assertEqual(self.run_proj(d).sum(),8)
        self.assertEqual(self.run_proj(d)[3,4],0)

    def test_no_duplicate_support(self):
        self.r[:]=self.r[3,4].copy()
        self.assertFalse(self.run_proj().any())

    def test_two_competing_components_abstain(self):
        self.m[6:9,7:10]=1
        self.assertFalse(self.run_proj().any())

    def test_only_closest_projected_surface_used(self):
        self.m[5:8,3:6]=1
        self.r[5:8,3:6]=self.r[2:5,3:6]
        self.s[5:8,3:6]=900
        self.assertFalse(self.run_proj(np.full_like(self.s,1000)).any())
        self.assertEqual(int(self.run_proj(np.full_like(self.s,900)).sum()),9)

    def test_points_behind_camera(self):
        pose=self.eye.copy()
        pose[:3,:3]=np.diag([-1,1,-1])
        self.assertFalse(self.run_proj(sp=pose).any())

    def test_reject_invalid_transform(self):
        pose=self.eye.copy()
        pose[0,0]=2
        with self.assertRaises(ValueError):
            self.run_proj(tp=pose)


class BoundaryTests(unittest.TestCase):
    def test_transition_uses_precommand_observation(self):
        a=np.ones((20,8))
        a[8:,7]=-1
        self.assertEqual(boundary(a),8)
        a[7,7]=0
        with self.assertRaises(ValueError):
            boundary(a)

    def test_no_short_or_impulse_transition(self):
        a=np.ones((20,8))
        a[10,7]=-1
        with self.assertRaises(ValueError):
            boundary(a)

    def test_swap_only_the_finger_never_mutates_sources(self):
        pre={"state":np.arange(8,dtype=float)[None], "depth":object()}
        post={"state":np.full((1,8),2.)}
        changed=swap_opening(pre,post)
        np.testing.assert_array_equal(changed["state"][0,:7],pre["state"][0,:7])
        self.assertIs(changed["depth"],pre["depth"])
        self.assertEqual(changed["state"][0,7],2)
        self.assertEqual(pre["state"][0,7],7)


if __name__=="__main__":
    unittest.main()
