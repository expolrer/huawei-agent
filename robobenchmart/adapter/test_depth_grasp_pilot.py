import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from depth_grasp_contract import action_window, cohort, fill_depth
from assemble_depth_grasp_cohort import select_recordings
from check_depth_grasp_readiness import compare as compare_drift
from depth_grasp_sampler import BOUNDED_DDIM, ddim_update, sampling_steps
from depth_grasp_trajectory_bc import fit_cohort
from collect_depth_grasp_verified_rear import signed_axis_gap
from evaluate_depth_grasp_dit import build_manifest, completed_prefix, rollout_prepared, select_preflight
from launch_depth_grasp_eval import resolve_artifacts, resolve_weights, check_cohort
from summarize_depth_grasp_eval import summarize
from train_depth_grasp_dit import DepthDiT, cosine_schedule, restore_training


class DepthPilotTest(unittest.TestCase):
    def test_whole_trajectory_fit_rejects_train_validation_actor_overlap(self):
        first=dict(job=dict(id=0,actor="shared"))
        second=dict(job=dict(id=1,actor="shared"))
        with self.assertRaisesRegex(ValueError,"disjoint"):
            fit_cohort(Path("unused_input"),Path("unused_output"),[first],[second],{})

    def test_prepared_rollout_neither_resets_nor_overrides_learned_gripper(self):
        commands = []

        class Capture:
            def __init__(self, env, obs, *args, body_target, **kwargs):
                self.unwrapped = env.unwrapped
                self.joint_names = names
                self.body = body_target
                self.events = []
                self.contacts = set()
                self.max_base_drift = self.max_lift_drift = 0.

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def register_rear(self, job):
                pass

            def read(self, command):
                return dict(head_mask=np.ones((2, 2), np.uint8), state=np.zeros(8), action=command[:8])

            def tick(self, q, g):
                commands.append((q.copy(), g))
                self.events.append(dict(held=True, clearance_m=.020, target_neighbor_contact=False))

        names = [f"joint{i}" for i in range(7)]
        robot = SimpleNamespace(get_active_joints=lambda: [SimpleNamespace(name=n) for n in names],
                                qlimits=np.array([[[-2., 2.]] * 7]))
        env = SimpleNamespace(unwrapped=SimpleNamespace(control_freq=20, agent=SimpleNamespace(robot=robot)))
        sim = SimpleNamespace(Capture=Capture, Rejected=ValueError, collect=SimpleNamespace(
            as_numpy=np.asarray, arm_state=lambda *a: np.zeros(8)))
        policy = SimpleNamespace(device="cpu", predict=lambda frame, rng: np.tile([.1] * 7 + [-.7], (3, 1)))
        job = dict(id=1, actor="bottle", sku="sku", level=2, column=1, row=2, rollout_seed=42)
        controls = dict(control_hz=20, chunk=3, max_steps=12, require_consecutive_holds=6, clearance_m=.017)
        result = rollout_prepared(sim, env, policy, (None, None, None, None, np.zeros(5), {}, job),
                                  controls, record_start=True)
        self.assertTrue(result["held_clear"])
        self.assertEqual(len(commands), 11)
        self.assertTrue(np.allclose(commands[0][0], .045))
        self.assertTrue(all(g == -.7 for _, g in commands))
        self.assertEqual(set(result["initial_observation_sha256"]), {"head_mask", "state"})
        plans=[]

        def predict(frame,rng):
            values=torch.rand((16,8),generator=rng).numpy()
            plans.append(values.copy())
            return values

        policy.predict=predict
        args=(sim,env,policy,(None,None,None,None,np.zeros(5),{},job),controls)
        commands.clear()
        without_log=rollout_prepared(*args)
        without_commands=np.array([np.r_[q,g] for q,g in commands])
        without_plans=np.stack(plans)
        commands.clear()
        plans.clear()
        logged=rollout_prepared(*args,record_plans=True)
        decoded=logged.pop("decoded_plans")
        self.assertEqual(without_log,logged)
        np.testing.assert_array_equal(without_commands,np.array([np.r_[q,g] for q,g in commands]))
        np.testing.assert_array_equal(without_plans,np.stack(plans))
        self.assertEqual([p["first_control_step"] for p in decoded],[1,4,7,10])
        np.testing.assert_array_equal([p["actions"] for p in decoded],without_plans)

    def test_ddim_clipping_keeps_noise_consistent(self):
        steps=sampling_steps(BOUNDED_DDIM)
        self.assertEqual((len(steps),steps[0],steps[-1]),(20,95,0))
        self.assertTrue(all(a>b for a,b in zip(steps,steps[1:])))
        alpha=torch.tensor(.004)
        next_alpha=torch.tensor(.02)
        noisy=torch.tensor([1.8,-2.1,.02])
        eps=torch.zeros_like(noisy)
        x0=ddim_update(noisy,eps,alpha,None,3.)
        self.assertTrue((x0.abs()<=3).all())
        consistent=(noisy-alpha.sqrt()*x0)/(1-alpha).sqrt()
        expected=next_alpha.sqrt()*x0+(1-next_alpha).sqrt()*consistent
        self.assertTrue(torch.allclose(ddim_update(noisy,eps,alpha,next_alpha,3.),expected))
        self.assertTrue(torch.allclose(ddim_update(noisy,eps,alpha,None),noisy/alpha.sqrt()))

    def test_readiness_distinguishes_drift_from_policy_failure(self):
        before=[]
        held=[]
        for level in (2,3,4):
            for group,modes in (("matched",("idle","expert","epoch15","epoch125")),
                                ("nominal",("idle","epoch15","epoch125"))):
                for mode in modes:
                    expert=mode=="expert"
                    row=dict(level=level,group=group,mode=mode,sku=str(level),
                             realized_base_in_shelf=np.eye(4).tolist(),realized_initial_lift_m=.1,
                             steps=600,max_base_drift_m=.003,max_lift_drift_m=.001,
                             held_clear=expert,error=None,forbidden_contacts=[],ever_lost_after_grasp=False,
                             end_reason="held_clear" if expert else "timeout")
                    before.append(row)
                    held.append(dict(row,base_hold_joint_target=[0.,0.,0.]))
        held[2].update(end_reason="guard_rejected",error="contact",forbidden_contacts=[["robot_shelf"]])
        self.assertEqual(compare_drift(before,held)["policy_cases"],12)
        held[2]["max_base_drift_m"]=.01201
        with self.assertRaisesRegex(ValueError,"drift"):
            compare_drift(before,held)
        held[2]["max_base_drift_m"]=.003
        held[2]["realized_initial_lift_m"]+=.001
        with self.assertRaisesRegex(ValueError,"starting pose"):
            compare_drift(before,held)

    def test_restore_legacy_weights_optimizer_and_metrics(self):
        source=torch.nn.Linear(2,1)
        optimizer=torch.optim.AdamW(source.parameters(),lr=1e-4)
        x=torch.ones((1,2))
        source(x).square().sum().backward()
        optimizer.step()
        history=[dict(epoch=1,train_epsilon_mse=.21,validation_epsilon_mse=.11)]
        stats=dict(state_mean=torch.zeros(17),state_std=torch.ones(17),
                   action_mean=torch.zeros(8),action_std=torch.ones(8))
        contract=dict(geometry="upright_round",training_episode_ids=[17])
        with TemporaryDirectory() as folder:
            path=Path(folder)/"latest.pt"
            torch.save(dict(epoch=1,smoke_only=False,model=source.state_dict(),
                            optimizer=optimizer.state_dict(),normalizer=stats,**contract),path)
            path.with_name("metrics.json").write_text(json.dumps(history))
            other=torch.nn.Linear(2,1)
            restored=torch.optim.AdamW(other.parameters(),lr=9e-4)
            self.assertEqual(restore_training(path,other,restored,contract,1)[:2],(1,history))
            self.assertEqual(restored.param_groups[0]["lr"],1e-4)
            for model,opt in ((source,optimizer),(other,restored)):
                opt.zero_grad(set_to_none=True)
                model(x).square().sum().backward()
                opt.step()
            self.assertTrue(torch.equal(source(x),other(x)))
            with self.assertRaisesRegex(ValueError,"episode split"):
                restore_training(path,other,restored,dict(training_episode_ids=[42]),1)

    def test_rear_projection_certifies_only_strict_geometric_separation(self):
        axis=np.array([0.,1.,0.])
        a=np.array([[0.,0.,0.],[0.,.05,0.],[.05,.04,.2]])
        b=a+[.001,.050074,0.]
        self.assertAlmostEqual(signed_axis_gap(a,b,axis),.000074)
        self.assertAlmostEqual(signed_axis_gap(a,b-[0.,.000074,0.],axis),0.)
        self.assertLess(signed_axis_gap(a,b-[0.,.004,0.],axis),0.)
        with self.assertRaisesRegex(ValueError,"Invalid geometry"):
            signed_axis_gap(a,b,[0.,2.,0.])

    def test_eval_launcher_binds_repair_weights_to_exact_cohort(self):
        scene=dict(placement_records=[dict(level=l,row=r,column=c,actor=f"{l}-{r}-{c}")
                   for l in (2,3,4) for r in (1,2,3) for c in range(12)])
        plan=cohort(scene)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            original=root/"episodes"
            repair=root/"repair_missing_v02"
            data=repair/"verified_episodes"
            checkpoint=repair/"model/latest.pt"
            for folder in (original,data,checkpoint.parent):
                folder.mkdir(parents=True)
            for folder in (original,data):
                (folder/"plan.json").write_text(json.dumps(plan),encoding="utf-8")
            (data/"progress.json").write_text(json.dumps([dict(job=j,status="accepted") for j in plan]),
                                              encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"Exactly one"):
                resolve_artifacts(root)
            checkpoint.touch()
            receipt=dict(phase="training_finished",accepted=50,checkpoint=str(checkpoint))
            (repair/"status.json").write_text(json.dumps(receipt),encoding="utf-8")
            self.assertEqual(resolve_artifacts(root),(checkpoint.resolve(),data))
            continuation=root/"continuation125_v01/model"
            continuation.mkdir(parents=True)
            metrics=[dict(epoch=i,validation_epsilon_mse=abs(i-15)) for i in range(1,126)]
            (continuation/"latest.pt").touch()
            (continuation/"best_val.pt").touch()
            (continuation/"metrics.json").write_text(json.dumps(metrics))
            (continuation/"best_validation.json").write_text(json.dumps(metrics[14]))
            self.assertEqual(resolve_weights(root,"latest"),(continuation/"latest.pt",data,125))
            self.assertEqual(resolve_weights(root,"best-val"),(continuation/"best_val.pt",data,15))
            payload=dict(smoke_only=False,epoch=1,
                         training_episode_ids=[j["id"] for j in plan if j["split"]=="train"],
                         validation_episode_ids=[j["id"] for j in plan if j["split"]=="validation"],
                         train_episode_count=41,validation_episode_count=9)
            check_cohort(root,data,payload)
            later=root/"repair_verified_rear_v01"
            later_checkpoint=later/"model/latest.pt"
            later_checkpoint.parent.mkdir(parents=True)
            later_checkpoint.touch()
            later_data=later/"verified_episodes"
            later_data.mkdir()
            for name in ("plan.json","progress.json"):
                (later_data/name).write_bytes((data/name).read_bytes())
            (repair/"status.json").write_text(json.dumps(dict(phase="unresolved")),encoding="utf-8")
            (later/"status.json").write_text(json.dumps(dict(receipt,checkpoint=str(later_checkpoint))),
                                             encoding="utf-8")
            self.assertEqual(resolve_artifacts(root),(later_checkpoint.resolve(),later_data))
            check_cohort(root,later_data,payload)
            payload["training_episode_ids"][0]=99
            with self.assertRaisesRegex(ValueError,"locked train split"):
                check_cohort(root,data,payload)

    def test_repair_can_only_fill_the_original_case_once(self):
        manifest=dict(placement_records=[dict(level=l,row=r,column=c,actor=f"{l}-{r}-{c}")
                 for l in (2,3,4) for r in (1,2,3) for c in range(12)])
        plan=cohort(manifest)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/"plan.json"
            path.write_text(json.dumps(plan),encoding="utf-8")
            before,after=root/"original",root/"repair"
            before.mkdir()
            after.mkdir()
            rows=[dict(job=plan[0],status="accepted",file="ep_000.npz"),
                  dict(job=plan[7],status="rejected")]
            fixed=dict(job=plan[7],status="accepted",file="ep_007.npz")
            (before/"progress.json").write_text(json.dumps(rows),encoding="utf-8")
            (after/"progress.json").write_text(json.dumps([fixed]),encoding="utf-8")
            _,chosen=select_recordings(path,[before,after])
            self.assertEqual(set(chosen),{0,7})
            with self.assertRaisesRegex(ValueError,"duplicate"):
                select_recordings(path,[before,after,after])
            wrong=dict(fixed,job=dict(plan[7],errors=[0]*4))
            (after/"progress.json").write_text(json.dumps([wrong]),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"frozen cohort"):
                select_recordings(path,[before,after])

    def test_eval_resume_requires_exact_terminal_prefix(self):
        jobs=[dict(id=i,actor=f"actor_{i}",sku="test",level=2,column=1,row=i+1)
              for i in range(2)]
        j=jobs[0].copy()
        j["job_id"]=j.pop("id")
        j["end_reason"]="timeout"
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"results.jsonl"
            self.assertEqual(completed_prefix(path,jobs),0)
            path.write_text(json.dumps(j)+"\n",encoding="utf-8")
            self.assertEqual(completed_prefix(path,jobs),1)
            path.write_text(json.dumps(j)+"\n"+json.dumps(j)+"\n",encoding="utf-8")
            with self.assertRaises(ValueError):
                completed_prefix(path,jobs)
            path.write_text(json.dumps(j),encoding="utf-8")
            with self.assertRaises(ValueError):
                completed_prefix(path,jobs)

    def test_all_slot_eval_does_not_remove_neighbors_or_use_basket(self):
        placements=[dict(level=l,column=c,row=r,sku=f"{l}-{c}",actor=f"{l}-{c}-{r}")
                    for l in (2,3,4) for c in range(1,13) for r in (1,2,3)]
        m=build_manifest(dict(status="placement_verified",placement_records=placements))
        self.assertEqual((m["products"],m["slots"],m["episodes"]),(36,108,540))
        self.assertFalse(m["control"]["placement_enabled"])
        self.assertEqual(len({j["id"] for j in m["jobs"]}),540)
        preflight=select_preflight(m)
        held=build_manifest(dict(status="placement_verified",placement_records=placements),base_hold=True)
        self.assertEqual(m["jobs"],held["jobs"])
        self.assertEqual(m["control"],{k:v for k,v in held["control"].items() if k!="base_hold"})
        self.assertNotEqual(m["protocol"],held["protocol"])
        held_preflight=select_preflight(held)
        self.assertEqual(preflight["jobs"],held_preflight["jobs"])
        self.assertNotEqual(preflight["protocol"],held_preflight["protocol"])
        self.assertEqual(summarize(held,[])["protocol"],held["protocol"])
        with self.assertRaisesRegex(ValueError,"540-case"):
            summarize(held_preflight,[])
        self.assertEqual([j["level"] for j in preflight["jobs"]],[2,3,4])
        self.assertEqual(len(m["jobs"]),540)
        with self.assertRaisesRegex(ValueError,"540-case"):
            summarize(preflight,[])
        for j in m["jobs"]:
            self.assertEqual(j["removed_front_actors"],
                             [f"{j['level']}-{j['column']}-{r}" for r in range(1,j["row"])])
        rows=[dict(sku=m["jobs"][0]["sku"],job_id=i,end_reason=reason,reached_grasp=g,held_clear=c)
              for i,(reason,g,c) in enumerate((("fixture_setup_rejected",False,False),
                                              ("timeout",True,False),("held_clear",True,True)))]
        report=summarize(m,rows)
        self.assertFalse(report["all_jobs_recorded"])
        self.assertEqual(report["total"]["policy_rollouts"],2)
        self.assertEqual(report["total"]["grasp_rate"],1.0)
        self.assertEqual(report["total"]["held_clear_rate"],.5)

    def test_depth_validity(self):
        raw=np.array([[0,600,0],[600,0,610],[0,605,900]],dtype=np.uint16)
        d,old,new=fill_depth(raw,200,3500,25)
        self.assertEqual((old[1,1],new[1,1],d[1,1]),(0,1,603))
        self.assertEqual((old[0,0],new[0,0],d[0,0]),(0,0,0))
        self.assertTrue(np.array_equal(d[old==1],raw[old==1]))
        raw[1,2]=800
        self.assertFalse(fill_depth(raw,200,3500,25)[2][1,1])

    def test_splits_are_fixed_and_disjoint(self):
        records=[dict(level=l,row=r,column=c,actor=f"{l}-{r}-{c}")
                 for l in (2,3,4) for r in (1,2,3) for c in range(12)]
        a=cohort(dict(placement_records=records))
        self.assertEqual(a,cohort(dict(placement_records=records)))
        self.assertEqual(len({p["actor"] for p in a}),50)
        self.assertEqual(sum(p["split"]=="validation" for p in a),9)
        self.assertEqual(len({(p["level"],p["row"]) for p in a if p["split"]=="validation"}),9)

    def test_action_padding_never_crosses_episode(self):
        data=np.arange(24,dtype=np.float32).reshape(3,8)
        seq,mask=action_window(data,2)
        self.assertEqual(seq.shape,(16,8))
        self.assertEqual(mask.sum(),1)
        np.testing.assert_array_equal(seq[0],data[-1])

    def test_dit_forward_backward(self):
        torch.set_num_threads(2)
        model=DepthDiT()
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
        before=model.out[-1].weight.detach().clone()
        pred=model(torch.randn(2,16,8),torch.tensor([0,49]),torch.randn(2,4,96,96),
                   torch.randn(2,3,96,96),torch.randn(2,17))
        self.assertEqual(pred.shape,(2,16,8))
        pred.square().mean().backward()
        opt.step()
        self.assertFalse(torch.equal(before,model.out[-1].weight))
        alpha=cosine_schedule("cpu")
        self.assertTrue(bool(torch.all(alpha[1:]<alpha[:-1])))


if __name__=="__main__":
    unittest.main()
