from itertools import product
from types import SimpleNamespace
import unittest
import numpy as np
from bottle_rotation_budget import spin_limits, tilt_shift_review

from bottle_rotation_budget import audit_lanes, observed_envelope, quarter_span, rotation_budget, shift_review


class EnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.v=np.array(list(product([-.03,.03],[-.04,.04],[0.,.2])))
        self.cell=SimpleNamespace(front=0.,back=.5,x_min=-.1,x_max=.1,margin=.002,floor=0.,ceiling=.4)

    def sample(self,i,offset):
        pose=np.eye(4)
        pose[:3,3]=offset
        return dict(tick=i,phase="right",actor_pose_slot=pose,non_target_arm_contacts=[],
                    new_product_contacts=[],target_neighbor_contact=False,neighbor_disturbed=False)

    def test_diameter_and_axis(self):
        self.assertAlmostEqual(quarter_span(self.v),np.sqrt(.05))
        row=rotation_budget(self.v,self.cell,[0.,.05],.1)
        self.assertEqual(row["constraint"],"horizontal_exceeds_lane")
        self.assertAlmostEqual(row["full_front_clearance_travel_mm"],102)
        self.assertAlmostEqual(observed_envelope(self.v,[0.,0.,0.],[1,0,0],self.cell)["front_mm"],-50)
        with self.assertRaises(ValueError):
            observed_envelope(self.v,[0.,0.,0.],[0.,0.,0.],self.cell)

    def test_clipping_separates_contacts(self):
        rows=[self.sample(0,[0.,.05,0]),self.sample(1,[.2,-.05,0]),self.sample(2,[.08,.05,0])]
        result=audit_lanes([self.v],rows,self.cell)
        self.assertEqual(result["outside_ticks"],1)
        self.assertEqual(result["first_outside"],2)
        self.assertEqual(result["neighbor_contacts"],0)
        self.assertAlmostEqual(result["worst"]["margin_mm"],-10.)
        self.assertAlmostEqual(result["added_overhang_mm"],10.)
        prior=audit_lanes([self.v],[self.sample(0,[.08,.05,0]),self.sample(1,[.084,.05,0])],self.cell)
        self.assertAlmostEqual(prior["added_overhang_mm"],4.)
        with self.assertRaises(ValueError):
            audit_lanes([self.v],rows[1:],self.cell)
        rows[-1]["actor_pose_slot"][0,0]=-1
        with self.assertRaises(ValueError):
            audit_lanes([self.v],rows,self.cell)

    def test_shift_review(self):
        def at(x,y=0,axis=(0,0,1)):
            return observed_envelope(self.v,[x,y,0],axis,self.cell)
        self.assertEqual(shift_review([at(.09,-.06)])["status"],"clear_front")
        self.assertAlmostEqual(shift_review([at(.065),at(0),at(-.09,-.06)])["nearest_mm"],-17)
        self.assertEqual(shift_review([at(.065),at(-.065)])["status"],"varying_offset")
        self.assertEqual(shift_review([at(0,0,(1,0,0))])["status"],"insufficient_width")

    def test_independent_spin(self):
        row=spin_limits(self.v,.196)
        self.assertAlmostEqual(row["width_m"],np.sqrt(.05))
        theta=np.radians(row["max_tilt_deg"])
        self.assertAlmostEqual(.2*np.sin(theta)+.1*np.cos(theta),.196)
        self.assertLess(theta,np.arctan2(.2,.1))
        self.assertFalse(spin_limits(self.v,.099)["upright_fits"])
        self.assertEqual(spin_limits(self.v,.23)["max_tilt_deg"],90)
        v=self.v+[.02,0,0]
        self.assertGreater(spin_limits(v,.196)["width_m"],quarter_span(v))

    def test_tilt_interval(self):
        def span(a,b):
            return dict(clear_front=False,dx_min_mm=a,dx_max_mm=b)
        rows=[span(-1,1),span(-4,-1),span(-7,-4)]
        fit=tilt_shift_review(rows,[0,.5,1])
        self.assertEqual(fit["offsets_mm"],[0,-2.75,-5.5])
        self.assertFalse(fit["motion_authorized"])
        self.assertEqual(tilt_shift_review(rows[1:],[0,1])["status"],"anchor_outside")
        self.assertEqual(tilt_shift_review(rows+[span(1,2)],[0,.5,.8,1])["status"],"no_fit")
        with self.assertRaises(ValueError):
            tilt_shift_review(rows,[0,.5,.3])

    def test_crossing_edge_at_front(self):
        row=self.sample(0,[.06,0,0])
        tetra=np.array([[.1,-.1,0],[0,.1,0],[0,.1,.1],[-.05,.1,0]])
        result=audit_lanes([tetra],[row],self.cell)
        self.assertAlmostEqual(result["worst"]["margin_mm"],-10.)
