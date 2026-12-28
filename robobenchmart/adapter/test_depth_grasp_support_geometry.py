import unittest

import numpy as np

from depth_grasp_support_geometry import flatten_proxy_foot,same_mass_properties,support_followup_skus,upright_angles


class ProxyFootTest(unittest.TestCase):
    def test_followup_does_not_retest_completed_or_unaffected_columns(self):
        skus=("candidate","already_fixed","stable","already_passed")
        cases=[dict(sku=s,authored_support=dict(max_tilt_deg=[v]),adjusted_support=dict(max_tilt_deg=[.15]))
               for s,v in zip(skus,(3.,3.,1.,3.))]
        base=[dict(sku=s,completed_without_prior_row_disturbance=s=="already_passed") for s in skus]
        self.assertEqual(support_followup_skus(cases,base,{"already_fixed"}),{"candidate"})
        with self.assertRaises(ValueError):
            support_followup_skus(cases,base[:-1],set())

    def test_tilt_separates_yaw_rotation_and_ignores_quaternion_sign(self):
        w,z=np.cos(np.pi/3.),np.sin(np.pi/3.)
        w2,x=np.cos(np.pi/36.),np.sin(np.pi/36.)
        q=np.array([[w,0.,0.,z],[-w,0.,0.,-z],[w2,x,0.,0.]])
        tilt,yaw=upright_angles(q)
        np.testing.assert_allclose(tilt,[0.,0.,10.],atol=1e-8)
        np.testing.assert_allclose(yaw,[120.,120.,0.],atol=1e-8)
        with self.assertRaisesRegex(ValueError,"Zero"):
            upright_angles([0.,0.,0.,0.])

    def test_mass_check_accepts_equivalent_inertia_frame_not_changed_inertia(self):
        a=(.1,np.array([.001,.001,.002]),np.array([0.,0.,.1]),[1.,0.,0.,0.])
        self.assertTrue(same_mass_properties(a,(a[0],a[1],a[2],[-1.,0.,0.,0.])))
        self.assertTrue(same_mass_properties(a,(a[0],a[1],a[2],[.7071,0.,0.,.7071])))
        self.assertFalse(same_mass_properties(a,(a[0],a[1]*1.05,a[2],[1.,0.,0.,0.])))

    def test_support_changes_only_the_low_ring_not_the_silhouette_bounds(self):
        angle=np.linspace(0.,2*np.pi,20,endpoint=False)
        rings=[np.stack([r*np.cos(angle),r*np.sin(angle),np.full_like(angle,z)],1)
               for r,z in [(.0003,0.),(.029,.0012),(.031,.04),(.01,.23)]]
        xyz=np.concatenate(rings)
        fixed,report=flatten_proxy_foot(xyz)
        np.testing.assert_array_equal(fixed[:,:2],xyz[:,:2])
        np.testing.assert_array_equal(fixed.min(0),xyz.min(0))
        np.testing.assert_array_equal(fixed.max(0),xyz.max(0))
        np.testing.assert_array_equal(fixed[20:40,2],np.zeros(20))
        self.assertAlmostEqual(report["lowered_ring_by_m"],.0012)
        with self.assertRaisesRegex(ValueError,"appreciable"):
            flatten_proxy_foot(fixed)
