import unittest

from omegaconf import OmegaConf

from final_checkpoint_workspace import FinalCheckpointMixin


class FakeBase:
    def save_checkpoint(self, path=None, *args, **kwargs):
        self.saved.append(path)
        return "saved"


class FakeWorkspace(FinalCheckpointMixin, FakeBase):
    def __init__(self, enabled=None):
        training = {} if enabled is None else {"save_milestone_copies": enabled}
        self.cfg = OmegaConf.create({"training": training})
        self.saved = []


class CheckpointCopyPolicyTests(unittest.TestCase):
    def test_existing_default_keeps_milestones(self):
        workspace = FakeWorkspace()
        self.assertEqual(workspace.save_checkpoint("/tmp/epoch_checkpoints/epoch=60.ckpt"), "saved")
        self.assertEqual(len(workspace.saved), 1)

    def test_low_space_policy_only_skips_extra_milestone(self):
        workspace = FakeWorkspace(False)
        workspace.save_checkpoint("/tmp/epoch_checkpoints/epoch=60.ckpt")
        self.assertEqual(workspace.saved, [])

    def test_latest_best_and_final_are_not_skipped(self):
        workspace = FakeWorkspace(False)
        for path in (None, "/tmp/checkpoints/epoch=60.ckpt", "/tmp/checkpoints/final.ckpt"):
            self.assertEqual(workspace.save_checkpoint(path), "saved")
        self.assertEqual(len(workspace.saved), 3)


if __name__ == "__main__":
    unittest.main()
