import unittest

import numpy as np

from depth_grasp_frontlock_admission import SlotEnvelope
from depth_grasp_visual_pregrasp import measured_pixels_in_slot, pregrasp_candidate


class VisualPregraspTest(unittest.TestCase):
    envelope=SlotEnvelope(.06,.015)
    estimate=[0,.045,.03]
    height=.20

    def body(self):
        a=np.linspace(-.8,.8,12)
        return np.c_[.03*np.sin(a), .045-.03*np.cos(a), np.linspace(.079,.094,12)]

    def test_slot_pose_maps_goal_and_approach_consistently(self):
        slot=np.eye(4)
        slot[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]]
        slot[:3,3]=[1,2,3]
        out=pregrasp_candidate(self.envelope,self.height,self.estimate,[self.body(),self.body()],slot,0)
        self.assertEqual(out["status"],"candidate_only")
        np.testing.assert_allclose(out["insertion_world_m"],[.9778,2,3.086])
        np.testing.assert_allclose(np.subtract(out["insertion_world_m"],out["pregrasp_world_m"]),[-.155,0,0])
        self.assertEqual(out["closing_world"],[0,1,0])

    def test_visible_neck_is_not_grasp_band_evidence(self):
        p=self.body()
        p[:,2]+=.06
        out=pregrasp_candidate(self.envelope,self.height,self.estimate,[p,p],np.eye(4),0)
        self.assertEqual(out["status"],"grasp_band_unobserved")
        self.assertNotIn("pregrasp_world_m",out)

    def test_correct_surface_does_not_override_stale_inventory(self):
        p=self.body()+[0,.06,0]
        out=pregrasp_candidate(self.envelope,self.height,[0,.105,.03],[p,p],np.eye(4),0)
        self.assertEqual(out["status"],"inconsistent_with_unretired_front")

    def test_unmeasured_depth_cannot_supply_points(self):
        d=np.array([[0,100,100,0]],dtype=np.uint16)
        ray=np.ones((1,4,3))
        p=measured_pixels_in_slot(d,ray,[0,0,1,1,3],np.eye(4),np.eye(4))
        np.testing.assert_array_equal(p,[[.1,.1,.1]])
        with self.assertRaises(ValueError):
            measured_pixels_in_slot(d,ray,[4],np.eye(4),np.eye(4))
