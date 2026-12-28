import unittest

from success_video_archive import eligible


class ArchiveTests(unittest.TestCase):
    def test_requires_both_task_success_and_valid_body_lock(self):
        self.assertTrue(eligible({"success": True, "environment_success": True, "body_lock_valid": True}))
        for missing in ("success", "environment_success", "body_lock_valid"):
            row = {"success": True, "environment_success": True, "body_lock_valid": True}
            row[missing] = False
            self.assertFalse(eligible(row))

    def test_does_not_export_legacy_unverified_success(self):
        self.assertFalse(eligible({"success": True}))
        self.assertFalse(eligible({"success": False}))


if __name__ == "__main__":
    unittest.main()
