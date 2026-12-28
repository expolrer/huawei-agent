import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from depth_grasp_latch_pairing import loss_candidate, same_unmodified_prefix, validate_grip_override
import test_depth_grasp_hold_stability as hold_evidence


class GripLatchPairTest(unittest.TestCase):
    def test_only_grip_changes_at_first_override_and_holds_until_exit(self):
        trial=dict(rows=[dict(actor="target",trace="a.json")])
        case=dict(row=1,actor="target",last_step=6)
        source=[dict(step=i,command_arm=[0.]*7,command_gripper=-1.) for i in range(1,11)]
        source[8]["command_gripper"]=.5
        latched=copy.deepcopy(source)
        latched[8]["command_gripper"]=-1.
        # Later feedback may change arm commands after a valid gripper-only intervention.
        latched[9]["command_arm"]=[.1]*7
        with patch("depth_grasp_latch_pairing.load",return_value=dict(steps=source)):
            self.assertTrue(validate_grip_override(Path("old"),trial,latched,case))
            self.assertFalse(validate_grip_override(Path("old"),trial,latched[:8],case))
            latched[8]["command_arm"]=[.1]*7
            with self.assertRaisesRegex(ValueError,"arm command"):
                validate_grip_override(Path("old"),trial,latched,case)
            latched[8]["command_arm"]=[0.]*7
            latched[9]["command_gripper"]=0.
            with self.assertRaisesRegex(ValueError,"reopening"):
                validate_grip_override(Path("old"),trial,latched,case)

    def test_selects_only_verified_physical_grasp_loss(self):
        r = dict(row=1,actor="target",reached_grasp=True,error="lost physical grasp on exit",trace="a.json")
        trial = dict(rows=[r])
        steps = hold_evidence.HoldStabilityEvidenceTest.trace([True]*6+[False],True)
        with patch("depth_grasp_latch_pairing.load",return_value=dict(steps=steps)):
            self.assertEqual(loss_candidate(Path("evidence"),trial)["last_step"],6)
            self.assertEqual(loss_candidate(Path("evidence"),trial)["later_loss_step"],7)
            r["error"] = "timeout"
            self.assertIsNone(loss_candidate(Path("evidence"),trial))

    def test_requires_identical_timeline_through_verified_grip(self):
        r = dict(row=1,actor="target",trace="a.json",initial_fingerprint={"camera":"same"})
        trial = dict(rows=[r],reset_after_start=False)
        frames = hold_evidence.HoldStabilityEvidenceTest.trace([True]*6+[False],True)
        changed = copy.deepcopy(frames)
        changed[6]["command_gripper"] = -1.
        trace = lambda p: dict(steps=changed if p.parent.name=="new" else frames)
        candidate = dict(row=1,actor="target",last_step=6)
        with patch("depth_grasp_latch_pairing.load",side_effect=trace):
            self.assertTrue(same_unmodified_prefix(Path("old"),trial,Path("new"),trial,candidate))
            changed[5]["command_gripper"] = -1.
            self.assertFalse(same_unmodified_prefix(Path("old"),trial,Path("new"),trial,candidate))
