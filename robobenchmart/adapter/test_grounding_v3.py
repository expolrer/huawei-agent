import unittest
import ast
from pathlib import Path

import numpy as np

from grounding_v3 import image_url, validate_box
from reference_candidates import overlap, propose, foreground_points
from grounding_readiness_v3 import summarize
from grounding_v3 import VERSION, PRODUCTS
from local_sam_grounding import segment_candidate


class GroundingTests(unittest.TestCase):
    def test_normalized_coordinates_reject_invalid_values(self):
        for value in ([0,0,1001,1000], [10,10,0,30], [0,0,float("nan"),30], [1,2,3]):
            with self.assertRaises(ValueError):
                validate_box(value)
        self.assertEqual(validate_box([0,0,1000,1000]), [0,0,1000,1000])

    def test_rgb_type_and_shape_are_validated(self):
        self.assertTrue(image_url(np.zeros((3,3,3),np.uint8)).startswith("data:image/png;base64,"))
        with self.assertRaises(ValueError):
            image_url(np.zeros((3,3),np.uint8))

    def test_template_proposals_recover_rgb_instance_without_labels(self):
        generator=np.random.default_rng(42)
        reference=generator.integers(60,220,(24,16,3),dtype=np.uint8)
        image=np.zeros((100,100,3),np.uint8)
        image[35:59,45:61]=reference
        rgba=np.dstack((reference,np.full((24,16),255,np.uint8)))
        proposals=propose(image,[rgba])
        self.assertGreater(len(proposals),0)
        self.assertGreater(overlap(proposals[0]["bbox"],[45,35,61,59]),0.8)

    def test_foreground_mask_does_not_need_current_segmentation(self):
        image=np.full((40,40,3),100,np.uint8)
        reference=np.full((8,8,4),100,np.uint8)
        reference[:,:,3]=255
        self.assertIsInstance(propose(image,[reference],limit=1),list)

    def test_readiness_is_fail_closed_and_excludes_reference_images(self):
        rows=[{"item":item,"seed":seed,"version":VERSION,"catalog_reference":False,
               "status":"box_returned","best_sku":{"iou":0.8,"coverage":0.9},
               "sam_best_sku":{"iou":0.9},"selected":{"coverage":0},
               "sam_selected":{"iou":0}} for item in PRODUCTS for seed in range(10)]
        report=summarize(rows)
        self.assertTrue(report["accepted"])
        self.assertEqual(report["items"]["nivea"]["correct_selected_setup_instance"],0)
        rows[0]["catalog_reference"]=True
        self.assertFalse(summarize(rows)["accepted"])

    def test_readiness_rejects_wide_wrong_or_missing_boxes(self):
        rows=[{"item":item,"seed":seed,"version":VERSION,"catalog_reference":False,
               "status":"box_returned","best_sku":{"iou":0.1,"coverage":1},
               "sam_best_sku":{"iou":0.9}} for item in PRODUCTS for seed in range(10)]
        self.assertFalse(summarize(rows)["accepted"])
        self.assertFalse(summarize([])["accepted"])

    def test_sam_selects_whole_package_not_label_or_shelf(self):
        class Predictor:
            def set_image(self,image):
                self.shape=image.shape[:2]
            def predict(self,**kwargs):
                masks=np.zeros((3,*self.shape),bool)
                masks[0,30:60,42:49]=True
                masks[1,30:60,30:60]=True
                masks[2,10:85,10:85]=True
                return masks,np.array([0.99,0.8,0.95]),None
            def reset_image(self):
                pass
        result=segment_candidate(Predictor(),np.zeros((100,100,3),np.uint8),[30,30,60,60])
        self.assertEqual(int(result.sum()),900)

    def test_sam_points_come_from_training_alpha_not_current_truth(self):
        reference=np.zeros((30,20,4),np.uint8)
        reference[3:27,4:16,3]=255
        points=foreground_points(reference,[100,200,140,260])
        self.assertEqual(len(points),5)
        self.assertTrue(all(108<x<132 and 206<y<254 for x,y in points))

    def test_tracker_uses_native_rgb_and_only_downsamples_its_output(self):
        source=ast.parse(Path(__file__).with_name("fetch_policy_server.py").read_text())
        original=next(node for node in source.body if isinstance(node,ast.ClassDef) and node.name=="FetchModel")
        method=next(node for node in original.body if isinstance(node,ast.FunctionDef) and node.name=="_cutie_step")
        class Base:
            def _cutie_step(self,rgb,initial_mask=None):
                self.seen=(rgb.shape,initial_mask.shape)
                return initial_mask
        cls=ast.ClassDef(name="FetchModel",bases=[ast.Name(id="Base",ctx=ast.Load())],keywords=[],body=[method],decorator_list=[])
        module=ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[]))
        namespace={"Base":Base,"np":np}
        exec(compile(module,"tracker_resolution_test","exec"),namespace)
        tracker=namespace["FetchModel"]()
        tracker.grounding_v3_catalog=Path("catalog")
        tracker.mask_mode="auto"
        tracker.observation={"planner_rgb":np.zeros((1024,1024,3),np.uint8)}
        output=tracker._cutie_step(np.zeros((256,256,3),np.uint8),np.ones((1024,1024),np.uint8))
        self.assertEqual(tracker.seen,((1024,1024,3),(1024,1024)))
        self.assertEqual(output.shape,(256,256))


if __name__ == "__main__":
    unittest.main()
