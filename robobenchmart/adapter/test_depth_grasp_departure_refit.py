from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from queue_depth_grasp_departure_refit import FIT_KEYS, SOURCE, run_pipeline, verify_refit


def rows(first, count):
    return [dict(job=dict(id=i),frames=9) for i in range(first,first+count)]


class DepartureRefitTest(unittest.TestCase):
    def test_unfinished_source_starts_no_stage(self):
        run=Mock()
        with patch("audit_depth_grasp_rollout_comparison.audit",return_value=dict(terminal=False)):
            with self.assertRaisesRegex(ValueError,"not terminal"):
                run_pipeline(Path("out"),run_stage=run,status=Mock(),stopped=lambda:False)
        run.assert_not_called()

    def test_capture_must_replay_all_three_rows_before_training(self):
        out=Path("out")
        a,r,n,x,v=rows(1,39),rows(40,54),rows(94,10),rows(200,3),rows(400,9)
        prior=a+r+n
        ids=lambda seq:[z["job"]["id"] for z in seq]
        old={k:"fixed" for k in FIT_KEYS}
        old.update(validation_episode_ids=ids(v),training_episode_ids=ids(prior))
        new=dict(old,training_episode_ids=ids(prior+x),pose_corrective_view_sha256="pose")
        receipt=dict(epochs=16,optimizer_updates=16*((sum(z["frames"] for z in prior+x)+15)//16),
                     promoted=False,candidate_sha256="fixed")
        plan=dict(checkpoint_sha256="fixed",rows=[dict(status="requires_physical_recheck")])
        captured=dict(attempted=1,verified=0,promoted=False)
        artifacts={SOURCE/"fit/protocol.json":old,out/"capture/protocol.json":dict(source=plan),
                   out/"fit/protocol.json":new,out/"fit/finished.json":receipt,
                   out/"capture/finished.json":captured,out/"comparison/finished.json":dict(columns=36),
                   Path("ref/variant.json"):dict(extended_robot_urdf="robot.urdf")}
        patches={
            "audit_depth_grasp_rollout_comparison.audit":dict(terminal=True,counts=dict(learned_full_pass=0)),
            "audit_depth_grasp_current_recovery.seal_departure_candidates":plan,
            "audit_depth_grasp_version_pairs.version_pairs":dict(candidate_terminal=True,candidate_checkpoint="fixed",overlap=36),
            "train_depth_grasp_rebuilt_dit.split":(None,a,v),"align_depth_grasp_opening.read_aligned":(a,"fixed"),
            "depth_grasp_corrective_view.read_recovery_views":(r,"fixed","fixed"),"depth_grasp_target_anchor.digest":"fixed",
        }
        with ExitStack() as stack:
            for target,result in patches.items():
                stack.enter_context(patch(target,return_value=result))
            stack.enter_context(patch.dict("sys.modules",{"collect_depth_grasp_pilot":SimpleNamespace(REF=Path("ref"))}))
            stack.enter_context(patch.object(Path,"resolve",return_value=Path("robot.urdf")))
            stack.enter_context(patch("queue_depth_grasp_departure_refit.read",side_effect=artifacts.__getitem__))
            stack.enter_context(patch("queue_depth_grasp_departure_refit.write"))
            read_views=stack.enter_context(patch("depth_grasp_corrective_view.read_supplemental_views"))
            for verified,expected in ((0,["align_depth_grasp_opening.py"]),
                (1,["align_depth_grasp_opening.py","train_depth_grasp_rebuilt_dit.py","evaluate_depth_grasp_rebuilt_scene.py"])):
                with self.subTest(verified=verified):
                    captured["verified"]=verified
                    read_views.side_effect=[(n,"fixed",[],None),(n,"fixed",x,"pose")]
                    run,status=Mock(),Mock()
                    run_pipeline(out,run_stage=run,status=status,stopped=lambda:False)
                    self.assertEqual([call.args[0] for call in run.call_args_list],expected)
                    self.assertEqual(status.call_args.args[0],"finished" if verified else "not_started")
                    self.assertEqual(run.call_args_list[0].args[-2:],("--pose-departure-side","before"))
                    self.assertIn("--pose-tool-fallback",run.call_args_list[0].args)
                    if verified:
                        for call in run.call_args_list[1:]:
                            self.assertIn("--next-row-corrective",call.args)
                            self.assertIn("--pose-corrective",call.args)

    def test_refit_rejects_short_update_count_and_reordered_labels(self):
        a,x=rows(1,4),rows(30,3)
        old={k:"fixed" for k in FIT_KEYS}
        old.update(validation_episode_ids=[10],training_episode_ids=[1,2,3,4])
        new=dict(old,pose_corrective_view_sha256="pose",training_episode_ids=[1,2,3,4,30,31,32])
        receipt=dict(epochs=16,optimizer_updates=64,candidate_sha256="weights",promoted=False)
        verify_refit(old,new,receipt,a,x,"pose","weights")
        for fail in (dict(receipt,optimizer_updates=63),dict(receipt,candidate_sha256="other")):
            with self.assertRaisesRegex(ValueError,"exact verified updates"):
                verify_refit(old,new,fail,a,x,"pose","weights")
        with self.assertRaisesRegex(ValueError,"exact verified updates"):
            verify_refit(old,dict(new,training_episode_ids=[1,2,4,3,30,31,32]),receipt,a,x,"pose","weights")
