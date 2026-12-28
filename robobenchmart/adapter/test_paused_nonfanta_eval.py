import json
import ast
from pathlib import Path
import tempfile
import unittest

from evaluate_paused_nonfanta import ITEMS, summarize, retryable_startup_timeout


class EvaluationTests(unittest.TestCase):
    def test_temporal_audit_detects_loss_while_grounded_instance_is_visible(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"results_auto.jsonl"
            path.write_text(json.dumps({"seed":7,"mask_mode":"auto","status":"completed","success":False})+"\n")
            audit=path.parent/"seed_000007_auto_target_audit.jsonl"
            frames=[{"grounded_instance":{"target_area":40,"iou":iou}} for iou in [0.9,0,0]]
            audit.write_text("\n".join(json.dumps(row) for row in frames)+"\n")
            self.assertEqual(summarize(path,[7])["tracking_longest_visible_loss_run"],2)
            frames[1]["grounded_instance"]["target_area"]=0
            audit.write_text("\n".join(json.dumps(row) for row in frames)+"\n")
            self.assertEqual(summarize(path,[7])["tracking_longest_visible_loss_run"],1)

    def test_only_startup_timeout_without_new_trials_is_retried(self):
        timeout = "Fetch policy server did not become ready"
        self.assertTrue(retryable_startup_timeout(1, 0, {"attempted": 0, "infrastructure_errors": 0}, timeout))
        self.assertFalse(retryable_startup_timeout(1, 0, {"attempted": 1, "infrastructure_errors": 0}, timeout))
        self.assertFalse(retryable_startup_timeout(1, 0, {"attempted": 0, "infrastructure_errors": 1}, timeout))
        self.assertFalse(retryable_startup_timeout(1, 0, {"attempted": 0, "infrastructure_errors": 0}, "CUDA error"))

    def test_four_objects_exclude_fanta(self):
        self.assertEqual(set(ITEMS), {"nivea", "stars", "nestle", "slam"})

    def test_partial_result_is_not_final_success_rate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            path.write_text(json.dumps({"seed": 7, "status": "completed", "success": True}) + "\n")
            value = summarize(path, [7, 8])
            self.assertEqual(value["successes"], 1)
            self.assertIsNone(value["success_rate"])
            self.assertFalse(value["complete"])

    def test_infrastructure_error_does_not_produce_a_final_score(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            path.write_text(json.dumps({"seed": 7, "status": "exception", "success": False}) + "\n")
            value = summarize(path, [7])
            self.assertEqual(value["infrastructure_errors"], 1)
            self.assertIsNone(value["success_rate"])

    def test_duplicate_seeds_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            row = json.dumps({"seed": 7, "status": "completed", "success": False}) + "\n"
            path.write_text(row * 2)
            with self.assertRaises(ValueError):
                summarize(path, [7])

    def test_complete_result_uses_all_fixed_seeds(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            path.write_text("\n".join(json.dumps({"seed": seed, "status": "completed", "success": seed == 7})
                                      for seed in [7, 8]) + "\n")
            self.assertEqual(summarize(path, [7, 8])["success_rate"], 0.5)

    def test_auto_payload_never_includes_simulator_truth(self):
        import numpy as np

        source = ast.parse(Path(__file__).with_name("eval_fixed_arm.py").read_text())
        function = next(node for node in source.body if isinstance(node, ast.FunctionDef)
                        and node.name == "model_observation")
        namespace = {"np": np, "HEAD_CAMERA": "head", "WRIST_CAMERA": "wrist",
                     "as_numpy": np.asarray, "arm_joint_names": lambda base: [],
                     "arm_state": lambda base, names: np.arange(8, dtype=np.float32)}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "eval_payload_test", "exec"), namespace)
        sensor = {key: {"rgb": np.zeros((1, 2, 2, 3), dtype=np.uint8),
                        "segmentation": np.full((1, 2, 2, 1), 99)} for key in ["head", "wrist"]}
        function = namespace["model_observation"]
        payload, _, _ = function({"sensor_data": sensor}, None, 7, "auto", None)
        self.assertEqual(set(payload), {"vision", "state", "additional_info"})
        self.assertEqual(payload["additional_info"], {"episode_seed": 7})
        self.assertTrue(all(set(value) == {"color"} for value in payload["vision"].values()))
        oracle, _, _ = function({"sensor_data": sensor}, None, 7, "oracle", 99)
        np.testing.assert_array_equal(oracle["oracle_mask"], np.ones((2, 2), dtype=np.uint8))
        import cv2
        from types import SimpleNamespace
        namespace.update(cv2=cv2,get_tcp_pose=lambda base:SimpleNamespace(p=np.array([0.,0.,2.])))
        parameters={"head":{"extrinsic_cv":np.eye(4)[None],"intrinsic_cv":np.eye(3)[None]}}
        high,head,_=function({"sensor_data":sensor,"sensor_param":parameters},None,7,"auto",None,True)
        self.assertEqual(head.shape,(256,256,3))
        self.assertEqual(set(high),{"vision","state","additional_info","planner_rgb"})
        self.assertNotIn("oracle_mask",high)
        self.assertEqual(high["additional_info"]["gripper_pixel"],[0.,0.])
        self.assertEqual(high["planner_rgb"].shape,(2,2,3))


if __name__ == "__main__":
    unittest.main()
