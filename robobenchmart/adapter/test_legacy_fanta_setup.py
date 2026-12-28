import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from legacy_fanta_setup import build_manifest


class LegacyFantaTests(unittest.TestCase):
    def test_adapter_contains_no_expert_task_actions_and_preserves_original(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "old.npz"
            np.savez_compressed(source, seed=1, instance_id=7, setup_actions=np.zeros((3, 13)),
                                robot_state=np.zeros((10, 8)), full_actions=np.full((10, 13), 99))
            report = root / "replay.json"
            report.write_text(json.dumps({"verified": True}))
            row = {"seed": 1, "npz": str(source), "report": str(report),
                   "attempt": {"seed": 1, "instance_id": 7,
                               "target_actor": "[ENV#0]_food.DRINKS_SODA.FantaSaborNaranja2L:0:1:2:0"}}
            manifest = root / "original.json"
            manifest.write_text(json.dumps({"task": "PickToBasketContFantaEnv_fixed_arm",
                                           "train": {"episodes": [row]}, "validation": {"episodes": []}}))
            before = source.read_bytes(), manifest.read_bytes()
            output = root / "adapter.json"
            build_manifest(manifest, output, root / "scene")
            adapted = json.loads(output.read_text())
            with np.load(adapted["train"]["episodes"][0]["npz"]) as data:
                self.assertNotIn("full_actions", data)
                self.assertNotIn("action", data)
                self.assertEqual(str(data["env_id"]), "PickToBasketContFantaEnv")
                self.assertEqual(data["robot_state"].shape, (1, 8))
            self.assertEqual((source.read_bytes(), manifest.read_bytes()), before)

    def test_fallback_cannot_relabel_other_tasks_as_fanta(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "manifest.json"
            source.write_text(json.dumps({"task": "PickToBasketContNiveaEnv"}))
            with self.assertRaises(ValueError):
                build_manifest(source, root / "adapter.json", root / "scene")


if __name__ == "__main__":
    unittest.main()
