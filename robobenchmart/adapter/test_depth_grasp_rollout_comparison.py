import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from audit_depth_grasp_rollout_comparison import audit, compare_pick


class EarlyStopEvidenceTest(unittest.TestCase):
    @staticmethod
    def trial(cmd, fail=None):
        return dict(preparation=[],steps=[dict(command_arm=[cmd]*7, measured_arm=[cmd*.5]*7,
                                               completed_guard_step=i!=fail) for i in range(18)])

    def test_failed_step_excluded_but_equal_early_windows_retained(self):
        pick=dict(actor="bottle",row=1,initial_fingerprint=dict(arm=[0.]*8))
        result=compare_pick(pick,pick,self.trial(0.),self.trial(.04,fail=10))
        self.assertEqual(set(result["prefixes"]),{1,6})
        self.assertAlmostEqual(result["prefixes"][6]["command_arm_mae_rad"],.04)
        self.assertAlmostEqual(result["prefixes"][6]["measured_arm_mae_rad"],.02)

    def test_near_but_not_identical_camera_observation_is_not_scored(self):
        a=dict(actor="bottle",row=1,initial_fingerprint=dict(sensors={"wrist":"a"},arm=[0.]*8))
        b=dict(a,initial_fingerprint=dict(sensors={"wrist":"b"},arm=[0.]*8))
        self.assertEqual(compare_pick(a,b,self.trial(0.),self.trial(.01))["prefixes"],{})

    def test_reevaluation_can_bind_an_external_fit_but_rejects_replaced_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            result=root/"recovered"/"comparison"
            result.mkdir(parents=True)
            fit=root/"original"/"fit"
            fit.mkdir(parents=True)
            weights=b"frozen checkpoint"
            digest=hashlib.sha256(weights).hexdigest()
            (fit/"latest.pt").write_bytes(weights)
            (fit/"finished.json").write_text(json.dumps({"candidate_sha256":digest}))
            lanes=[[{"actor":str(3*lane+row)} for row in range(3)] for lane in range(36)]
            (result/"protocol.json").write_text(json.dumps({
                "lanes":lanes,"all_fixed_stock_columns":True,"checkpoint_sha256":digest}))
            self.assertEqual(audit(result,fit=fit)["checked_weight_sha256"],digest)
            (fit/"latest.pt").write_bytes(b"different checkpoint")
            with self.assertRaises(ValueError):
                audit(result,fit=fit)
