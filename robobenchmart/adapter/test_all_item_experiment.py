import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from strict_sku_planner import StrictSkuPlanner
from validate_all_item_data import ITEMS, validate
from target_audit_metrics import mask_metrics, best_instance_metrics
import numpy as np
from evaluation_setup import load_preparation_target_actor


class FakePlanner:
    model = "Qwen3-VL-4B-Instruct"
    response = '{"bbox_2d":[10,20,100,200],"label":"Nivea"}'

    def __init__(self):
        self.requests = []
        self.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.create)))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.response))])

    def log(self, *args, **kwargs):
        pass

    def save_image(self, *args):
        pass


class ExperimentTests(unittest.TestCase):
    def test_preparation_target_not_always_nearest_instance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"setup.npz"
            np.savez(path,target_actor="product:rank5",oracle_mask=np.array([object()],dtype=object))
            self.assertEqual(load_preparation_target_actor(path),"product:rank5")

    def test_same_sku_is_scored_per_instance_not_union(self):
        seg=np.zeros((4,4),dtype=int);seg[:2,:2]=7;seg[2:,2:]=9
        result=best_instance_metrics(seg==7,seg,[7,9])
        self.assertEqual(result["instance_id"],7)
        self.assertEqual(result["iou"],1)
        self.assertEqual(mask_metrics(seg==7,np.isin(seg,[7,9]))["iou"],0.5)

    def test_mask_scoring_and_invisible_target(self):
        truth=np.zeros((4,4),dtype=bool);truth[:2,:2]=True
        self.assertEqual(mask_metrics(truth,truth)["iou"],1)
        pred=np.zeros_like(truth);pred[2:,2:]=True
        self.assertEqual(mask_metrics(pred,truth)["iou"],0)
        self.assertIsNone(mask_metrics(pred,np.zeros_like(truth))["iou"])
        self.assertTrue(mask_metrics(None,truth)["prediction_missing"])
        with self.assertRaises(ValueError):
            mask_metrics(pred,np.zeros((2,2),dtype=bool))

    def test_sku_preserved_in_bounding_request(self):
        fake = FakePlanner()
        planner = StrictSkuPlanner(fake, "Pick the Nivea Body Milk bottle.")
        result = planner.request_task("bounding_box_prediction", {
            "images":{"current_head_image":"data:image/png;base64,test"},
            "grasping_instruction":"Grasp the pink Vanish bottle on the right."})
        text = fake.requests[0]["messages"][0]["content"][0]["text"]
        self.assertIn("Required task and exact product identity: Pick the Nivea", text)
        self.assertIn("must not override product identity", text)
        self.assertIn("NOT pixels", text)
        self.assertEqual(fake.requests[0]["temperature"], 0)
        self.assertEqual(result["bbox_2d"], [10,20,100,200])

    def test_invisible_product_does_not_substitute(self):
        fake = FakePlanner()
        fake.response='{"visible": false, "bbox_2d": null}'
        with self.assertRaisesRegex(ValueError,"no substitute"):
            StrictSkuPlanner(fake,"Pick Nivea").request_task("bounding_box_prediction", {
                "images":{"current_head_image":"image"},"grasping_instruction":"other"})

    def test_all_five_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            result=validate(Path(tmp))
            self.assertFalse(result["ready"])
            self.assertEqual(result["missing_items"],list(ITEMS))
            self.assertEqual(result["expected_training_trajectories"],150)

    def build_data(self,root):
        for item in ITEMS:
            count=50 if item=="fanta" else 25
            folder=root/"data"/("fanta_100" if item=="fanta" else item+"_75")
            folder.mkdir(parents=True)
            manifest={"split_unit":"episode_seed" if item=="fanta" else "scene_and_seed",
                      "train_layouts":["train"],"validation_layouts":["val"]}
            for split,n,start in [("train",count,0),("validation",50,1000)]:
                rows=[]
                for seed in range(start,start+n):
                    npz=folder/f"{seed}.npz"; npz.touch()
                    report=folder/f"{seed}.json"; report.write_text('{"verified":true}')
                    rows.append({"seed":seed,"npz":str(npz),"report":str(report)})
                manifest[split]={"episodes":rows}
            for name,n in [(f"train_{count}.zarr",count),("val_50.zarr",50)]:
                meta=folder/name/"meta/episode_ends/.zarray"
                meta.parent.mkdir(parents=True)
                meta.write_text(json.dumps({"shape":[n]}))
            (folder/"split_manifest.json").write_text(json.dumps(manifest))

    def test_complete_requires_150_and_no_missing_product(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); self.build_data(root)
            result=validate(root)
            self.assertTrue(result["ready"])
            self.assertEqual(result["training_trajectories"],150)
            (root/"data/slam_75/split_manifest.json").unlink()
            result=validate(root)
            self.assertFalse(result["ready"])
            self.assertEqual(result["missing_items"],["slam"])

    def test_overlapping_seed_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); self.build_data(root)
            path=root/"data/stars_75/split_manifest.json"
            data=json.loads(path.read_text())
            data["validation"]["episodes"][0]["seed"]=0
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,"seed leakage"):
                validate(root)


if __name__=="__main__":
    unittest.main()
