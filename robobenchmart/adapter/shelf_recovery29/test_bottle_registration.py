import unittest
from importlib.util import find_spec
import numpy as np
from bottle_registration import landmarks, missing_candidates, register_bottle, mesh_band
from shape_skill import library,coverage_plan


class RegistrationTests(unittest.TestCase):
    def test_depth_reserves_and_order(self):
        from bottle_support_review import depth_candidates,rear_room
        v=np.array([[.03,0,0],[0,.03,.16],[-.03,0,0],[0,-.03,0]])
        gap=rear_room(v,[0,0],[0,.063],0)
        self.assertAlmostEqual(gap,3.)
        self.assertLess(rear_room(v,[0,0],[0,.063]),gap)
        self.assertEqual(depth_candidates(gap)[0]["outward_mm"],4)
        for item in depth_candidates(gap):
            self.assertGreaterEqual(item["rear_mm"]-item["tolerance_mm"],1)
            self.assertLessEqual(item["outward_mm"]+item["tolerance_mm"],10)
        self.assertFalse(depth_candidates(-10))
        with self.assertRaises(ValueError):
            rear_room(v,[0,0],[0,-.063])

    def setUp(self):
        self.stock=library()
        self.items={x["sku"]:x for x in self.stock}

    def test_shared_band_is_only_a_geometry_candidate(self):
        from unittest.mock import patch
        from bottle_registration import shared_geometry_band
        ref=self.items["FantaSaborNaranja2L"]
        with patch("bottle_registration.mesh_band",return_value={"mesh_band_passed":False}):
            for name in ("CocaColaPETProxy","PepsiPETProxy",ref["sku"]):
                item=self.items[name]
                row=shared_geometry_band(item,ref,None)
                self.assertAlmostEqual(row["from_base_mm"]/item["height"],145/300)
                self.assertFalse(row["motion_authorized"] or row["mesh_check"]["mesh_band_passed"])
            for name in ("TonicWaterCan","YogurtDrinkBottle"):
                self.assertIsNone(shared_geometry_band(self.items[name],ref,None))
        self.assertIsNone(ref["recipe"])

    def test_independent_donor_assignment(self):
        before=coverage_plan()
        rows=dict(missing_candidates(self.stock))
        self.assertEqual(len(rows),10)
        self.assertEqual({k for k,v in rows.items() if not v},
                         {"CocaColaPETProxy","PepsiPETProxy","FantaSaborNaranja2L"})
        for sku,options in rows.items():
            for row in options:
                self.assertIn(row["donor"],before["verified"])
                self.assertTrue(row["requires_support_review"])
                self.assertFalse(row["motion_authorized"])
                self.assertNotIn("recipe",row)
                self.assertLessEqual(row["profile_error"],.22)
                self.assertLessEqual(row["scale_error"],.4)
        self.assertEqual(before,coverage_plan())

    def test_passive_sites_require_mesh_and_follow_axis(self):
        from unittest.mock import patch
        from bottle_registration import registered_sites
        with patch('bottle_registration.mesh_band',return_value=dict(mesh_band_passed=False)) as check:
            self.assertIsNone(registered_sites(self.stock,'MineralWater',None,1.))
            check.return_value=dict(mesh_band_passed=True)
            self.assertIsNone(registered_sites(self.stock,'PepsiPETProxy',None,1.))
            a,b=[registered_sites(self.stock,'MineralWater',None,s) for s in (-1.,1.)]
            self.assertFalse(a['motion_authorized'])
            self.assertAlmostEqual(a['site'][1],-b['site'][1])
            self.assertAlmostEqual(a['site'][0]*1000,a['registration']['axial_mm'])

    def test_missing_landmarks_and_unverified_donor(self):
        self.assertIsNone(landmarks(np.ones(65)))
        with self.assertRaises(ValueError):
            landmarks([float("nan")]*65)
        self.assertIsNone(register_bottle(self.items["MineralWater"],self.items["SakeBottle"]))

    @unittest.skipUnless(find_spec("trimesh"),"requires simulation mesh environment")
    def test_mesh_diameter_and_wrong_asset(self):
        import trimesh
        item=self.items["MineralWater"]
        row=register_bottle(item,self.items["GenericRedWineBottle"])
        for radius,expected in ((.031,True),(.034,False)):
            mesh=trimesh.creation.cylinder(radius,.231,sections=48)
            mesh.apply_translation([0,0,.1155])
            self.assertEqual(mesh_band(mesh,item,row)["mesh_band_passed"],expected)
        mesh.apply_translation([0,0,.01])
        with self.assertRaises(ValueError):
            mesh_band(mesh,item,row)
