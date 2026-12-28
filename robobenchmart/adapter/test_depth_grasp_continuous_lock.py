import unittest

from audit_depth_grasp_frontlock_cohort import continuous_lock_violation
from depth_grasp_frontlock_admission import SlotEnvelope
from depth_grasp_frontlock_handoff import PickCounter


class ContinuousLockTest(unittest.TestCase):
    envelope=SlotEnvelope(.06,.015)

    def sample(self,y):
        return "observed",[0,y,.03],([],[])

    def step(self,held):
        return dict(completed_guard_step=True,contacts=[],event=dict(held=held,target_neighbor_contact=False))

    def test_future_hold_does_not_excuse_precontact_identity_violation(self):
        fit=[self.sample(.045),self.sample(.073),self.sample(-.07)]
        steps=[self.step(False),self.step(True),self.step(True)]
        self.assertEqual(continuous_lock_violation(fit,steps,self.envelope,0),
                         dict(frame=1,reason="inconsistent_with_unretired_front"))

    def test_verified_hold_allows_moving_out_but_subsequent_loss_blocks(self):
        fit=[self.sample(.045),self.sample(.03),self.sample(-.07)]
        steps=[self.step(True),self.step(True),self.step(True)]
        self.assertIsNone(continuous_lock_violation(fit,steps,self.envelope,0))
        steps[1]=self.step(False)
        self.assertEqual(continuous_lock_violation(fit,steps,self.envelope,0),
                         dict(frame=2,reason="independent_hold_lost"))

    def test_missing_frame_cannot_be_skipped(self):
        fit=[self.sample(.045),("no_observation",None,([],[])),self.sample(.046)]
        steps=[self.step(False)]*3
        self.assertEqual(continuous_lock_violation(fit,steps,self.envelope,0),
                         dict(frame=1,reason="visual_lock_not_observed"))

    def test_stricter_contact_policy_is_not_mixed_into_common_standard(self):
        fit=[self.sample(.045),self.sample(-.07)]
        steps=[self.step(True),self.step(True)]
        steps[0]["event"]["target_neighbor_contact"]=True
        self.assertIsNone(continuous_lock_violation(fit,steps,self.envelope,0))
        self.assertEqual(continuous_lock_violation(fit,steps,self.envelope,0,no_neighbor_contact=True),
                         dict(frame=1,reason="independent_neighbor_contact"))
        steps[0]["event"]["target_neighbor_contact"]=False
        steps[1]["event"]["target_neighbor_contact"]=True
        self.assertEqual(continuous_lock_violation(fit,steps,self.envelope,0,no_neighbor_contact=True),
                         dict(frame=None,after_final_command=2,reason="independent_neighbor_contact"))


class AttemptLedgerTest(unittest.TestCase):
    def resolve(self, ledger, visual, physical):
        return ledger.resolve(admitted=True,terminal_witness=True,independently_verified_exit=True,
                              visual_attempt=visual,exit_attempt=physical)

    def test_stale_evidence_cannot_retire_later_row(self):
        ledger=PickCounter(bind_attempts=True)
        self.assertFalse(self.resolve(ledger,"pick-1","pick-1"))
        ledger.begin(1,"pick-1")
        self.assertTrue(self.resolve(ledger,"pick-1","pick-1"))
        ledger.begin(2,"pick-2")
        self.assertFalse(self.resolve(ledger,"pick-2","pick-1"))
        self.assertFalse(self.resolve(ledger,"pick-1","pick-2"))
        self.assertFalse(self.resolve(ledger,"pick-2",None))
        self.assertFalse(ledger.reject("pick-1","stale failure"))
        self.assertEqual(ledger.removed,1)
        self.assertTrue(self.resolve(ledger,"pick-2","pick-2"))
        self.assertFalse(self.resolve(ledger,"pick-2","pick-2"))
        self.assertEqual(ledger.removed,2)

    def test_no_skipping_or_reuse_of_a_retired_attempt(self):
        ledger=PickCounter(bind_attempts=True)
        with self.assertRaises(ValueError):
            ledger.begin(2,"pick-2")
        ledger.begin(1,"pick-1")
        with self.assertRaises(ValueError):
            ledger.begin(1,"another-pick")
        self.assertTrue(self.resolve(ledger,"pick-1","pick-1"))
        with self.assertRaises(ValueError):
            ledger.begin(2,"pick-1")

    def test_visual_failure_blocks_next_stock(self):
        ledger=PickCounter(bind_attempts=True)
        ledger.begin(1,"pick-1")
        self.assertTrue(ledger.reject("pick-1","identity lost"))
        self.assertFalse(self.resolve(ledger,"pick-1","pick-1"))
        self.assertEqual(ledger.removed,0)
        with self.assertRaises(ValueError):
            ledger.begin(1,"pick-2")
