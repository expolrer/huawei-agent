import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from audit_depth_grasp_retirement_timing import stationary_close_window
from probe_depth_grasp_retirement_timing import require_probe, run


class RetirementTimingTest(unittest.TestCase):
    def recording(self):
        phase=np.repeat(np.arange(4),[24,12,12,6])
        state=np.zeros((len(phase),8),np.float32)
        action=state.copy()
        action[:24,7]=.6
        action[24:,7]=-1.
        trace=[dict(step=i+1,measured_tcp_xyz=[0.,0.,0.],target_xyz=[0.,0.,0.],measured_arm=[0.]*7,
                    measured_tcp_quat=[1.,0.,0.,0.],completed_guard_step=True,contacts=[],
                    event=dict(held=False,target_neighbor_contact=False)) for i in range(len(phase))]
        return state,action,phase,trace

    def test_plan_has_same_seven_tick_control_and_does_not_edit_labels(self):
        state,action,phase,trace=self.recording()
        original=action.copy()
        result=stationary_close_window(state,action,phase,trace)
        self.assertEqual((result["hypothetical_close_frame"],result["recorded_close_frame"],
                          result["planned_mutation_frames"]),(17,24,7))
        self.assertTrue(result["requires_physical_replay"])
        np.testing.assert_array_equal(action,original)

    def test_misaligned_observation_cannot_be_used(self):
        state,action,phase,trace=self.recording()
        state[17,2]=.01
        with self.assertRaisesRegex(ValueError,"aligned"):
            stationary_close_window(state,action,phase,trace)

    def test_candidate_rejects_target_motion_and_unpicked_contact(self):
        state,action,phase,trace=self.recording()
        trace[17]["target_xyz"][0]=.001
        with self.assertRaisesRegex(ValueError,"stationary close neighborhood"):
            stationary_close_window(state,action,phase,trace)
        trace[17]["target_xyz"][0]=0.
        trace[17]["event"]["target_neighbor_contact"]=True
        with self.assertRaisesRegex(ValueError,"unpicked"):
            stationary_close_window(state,action,phase,trace)

    def test_timing_probe_can_only_use_bound_second_row_and_never_export_labels(self):
        lane=[dict(actor=x) for x in "abc"]
        result=dict(rows=[dict(context_only=True),{},{}],reset_after_start=False)
        keep=dict(terminal_source=True,first_pick_trainable=False,second_actor="b",first_trace_sha256="receipt")
        change=dict(row=2,actor="b",first_context_sha256="receipt")
        require_probe(lane,result,keep,change,{},(None,)*4)
        require_probe(lane,result,keep,None,{},(None,)*4)
        for altered in (dict(change,row=1),dict(change,actor="c"),dict(change,first_context_sha256="different")):
            with self.assertRaisesRegex(ValueError,"unrelated row"):
                require_probe(lane,result,keep,altered,{},(None,)*4)
        with self.assertRaisesRegex(ValueError,"must not export"):
            require_probe(lane,result,keep,change,{},(None,None,lambda:None,None))
        with self.assertRaisesRegex(ValueError,"intact physical context"):
            require_probe(lane,dict(result,reset_after_start=True),keep,change,{},(None,)*4)

    def test_diagnostic_repeats_the_change_without_producing_training_records(self):
        lane=[dict(actor=x,row=i) for i,x in enumerate("abc",1)]
        witness=dict(terminal_source=True,first_pick_trainable=False,second_actor="b",first_trace_sha256="fixed",
                     second_initial_fingerprint={"state":"exact"})
        candidate=dict(row=2,actor="b",level=2,column=7,first_context_sha256="fixed",planned_mutation_frames=7)
        selected=dict(candidates=[candidate])
        record=dict(rows=[dict(context_only=True),{},{}],reset_after_start=False)
        invocations=[]
        installed=[]
        closed=[]
        original=object()

        def install():
            self.assertIs(fake.Capture,original)
            cls=type("Traced",(),{"trace":[]})
            fake.Capture=cls
            installed.append(cls)

        def replay(env, jobs, ref, scene, tucked, source, folder, **options):
            self.assertEqual(fake.Capture.trace,[])
            fake.Capture.trace.append("physical evidence")
            self.assertTrue(options["retirement_timing_probe"])
            v=options["early_close"]
            r=options["replay_audit"]
            require_probe(jobs,source,options["first_retirement_context"],v,r,(None,)*4)
            invocations.append(v)
            if v:
                r.update(expected_mutation_frames=7,passed_mutation_frames=7)
            r["independent_second_entry"]=witness["second_initial_fingerprint"]
            r["held_clear_rows"]=[dict(row=i,minimum_final_clearance_m=.02,max_base_drift_m=0.,
                                         max_lift_drift_m=0.) for i in range(1,4)]
            return [dict(actor=j["actor"],row=i+1,next_stock_max_m_deg={x["actor"]:[0.,0.] for x in jobs[i+1:]},
                         context_only=i==0) for i,j in enumerate(jobs)]

        fake=SimpleNamespace(mplib=SimpleNamespace(set_global_seed=lambda _:None),Rejected=RuntimeError,Capture=original)
        with TemporaryDirectory() as folder:
            root=Path(folder)
            view=root/"view"
            out=root/"out"
            (view/"level_2_column_07").mkdir(parents=True)
            out.mkdir()
            (view/"protocol.json").write_text(json.dumps({"candidates":[witness]}))
            (view/"level_2_column_07/lane.json").write_text(json.dumps(record))
            (out/"protocol.json").write_text(json.dumps(selected))
            with (patch.dict(sys.modules,{"collect_depth_grasp_pilot":fake,"collect_depth_grasp_uninterrupted":
                                         SimpleNamespace(replay=replay),"evaluate_depth_grasp_sequence":
                                         SimpleNamespace(install_trace=install)}),
                  patch("probe_depth_grasp_retirement_timing.plan",return_value=selected),
                  patch("probe_depth_grasp_retirement_timing.shutil.disk_usage",
                        return_value=SimpleNamespace(free=13*1024**3))):
                run(lambda:SimpleNamespace(close=lambda:closed.append(True)),[lane],None,None,None,out,root,view,123,selected)
                self.assertIs(fake.Capture,original)
                self.assertEqual(len(set(installed)),3)
                self.assertEqual(len(closed),3)

                def unavailable():
                    raise OSError("Scene initialization failed")

                failed=root/"failed"
                failed.mkdir()
                with self.assertRaisesRegex(OSError,"Scene initialization failed"):
                    run(unavailable,[lane],None,None,None,failed,root,view,123,selected)
                self.assertIs(fake.Capture,original)
                self.assertEqual(len(closed),3)
                self.assertFalse((failed/"finished.json").exists())
                failed_rows=json.loads((failed/"summary.json").read_text())
                self.assertEqual(failed_rows[0]["infrastructure_error"],"Scene initialization failed")
            self.assertEqual(invocations,[None,candidate,candidate])
            done=json.loads((out/"finished.json").read_text())
            self.assertEqual((done["attempted"],done["verified"],done["training_records_written"]),(1,1,0))
            self.assertFalse(list(out.rglob("*.npz")))
