import json
from pathlib import Path
import shutil
import tempfile
import unittest

import cv2
import numpy as np

from export_verified_success_video import export, export_stage


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
class VideoExportTests(unittest.TestCase):
    def fixture(self, group, full):
        n = 12
        writer = cv2.VideoWriter(str(group / "seed_000001_auto.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (512, 256))
        self.assertTrue(writer.isOpened())
        for i in range(n):
            frame = np.full((256, 512, 3), 40 + i * 10, dtype=np.uint8)
            writer.write(frame)
        writer.release()
        masks = np.zeros((n, 256, 256, 3), dtype=np.uint8)
        masks[:, 10:20, 10:20] = 1
        np.savez_compressed(group / "seed_000001_auto_audit_masks.npz", masks=masks, steps=np.arange(n))
        rows = [{"step": i, "grounded_instance": {"target_area": 100, "iou": 1, "precision": 1}, "max_body_drift": 0} for i in range(n)]
        (group / "seed_000001_auto_target_audit.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        result = {"seed": 1, "steps": n - 1, "source_control_hz": 20, "verified_full_success": full,
                  "verified_grasp_stage": True, "stage_tracking_verdict": {"passed": True},
                  "stage_evidence": {"body_lock_valid_at_event": True, "first_qualified_step": 1, "confirmed_step": 3},
                  "tracking_verdict": {"passed": True}}
        for key in ("success", "environment_success", "body_lock_valid", "is_obj_placed", "grounded_target_grasped",
                    "grounded_target_lifted", "grounded_target_placed", "grounded_target_released"):
            result[key] = full
        (group / "results_auto.jsonl").write_text(json.dumps(result) + "\n")

    def test_full_success_exports_terminal_frame_and_30fps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root, True)
            path = export(root, 1, "auto", "nivea", "scratch", root / "exports")
            metadata = json.loads(path.read_text())
            self.assertTrue(metadata["verified_full_success"])
            self.assertEqual(len(metadata["exports"]), 2)
            for row in metadata["exports"]:
                self.assertEqual(row["fps"], 30)

    def test_stage_export_is_explicitly_not_full_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root, False)
            path = export_stage(root, 1, "auto", "nivea", "scratch", root / "exports")
            metadata = json.loads(path.read_text())
            self.assertFalse(metadata["verified_full_success"])
            self.assertTrue(metadata["verified_grasp_stage"])
            self.assertTrue(all(row["fps"] == 30 for row in metadata["exports"]))
            with self.assertRaises(ValueError):
                export(root, 1, "auto", "nivea", "scratch", root / "bad")


if __name__ == "__main__":
    unittest.main()
