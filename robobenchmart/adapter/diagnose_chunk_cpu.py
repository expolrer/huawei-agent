"""CPU-only teacher-forced full-horizon probes, never part of the live evaluation."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  XFORMERS_DISABLED='1', PYTHONDONTWRITEBYTECODE='1')
from pathlib import Path
import gc
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'audits/chunk_horizon_cpu'


def save(name, value):
    p=OUT/name;temp=p.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(p)


def main():
    import fcntl
    import numpy as np
    import torch
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'report.json').exists():raise RuntimeError('Existing CPU diagnostic; do not overwrite')
    os.nice(19);torch.set_num_threads(1)
    sys.path[:0]=[str(ROOT),str(Path.home()/'robot/dexgraspvla'),str(Path.home()/'robot/dexgraspvla/scripts')]
    from latest_oracle_controller_server import OracleController
    from fetch_policy_server import ControllerModel
    from evaluate_oracle_check10 import sha
    manifest=json.loads((ROOT/'evaluations/five_weights_oracle10/protocol.json').read_text())
    checkpoint=manifest['models']['scratch_latest']['path']
    assert sha(checkpoint)==manifest['models']['scratch_latest']['sha256']
    split=json.loads((ROOT/'data/stars_75/split_manifest.json').read_text())
    entries=[('train',split['train']['episodes'][0]),
             ('validation',next(x for x in split['validation']['episodes'] if int(x['seed'])==100013))]
    save('status.json',dict(status='loading_cpu_model',checkpoint=checkpoint,gpu_used=False))
    model=OracleController(Path(checkpoint),'cpu')
    actual_policy=model.policy
    config=dict(action_horizon=actual_policy.action_horizon,
                inference_steps=actual_policy.num_inference_steps,
                scheduler=dict(actual_policy.noise_scheduler.config))
    reports=[]
    for split_name,entry in entries:
        with np.load(entry['npz'],allow_pickle=False) as data:
            head=data['head_rgbm'];wrist=data['wrist_rgb'];states=data['robot_state'];truth=data['action']
        closed=np.where(truth[:,7]<-.5)[0]
        release=int(np.where((np.arange(len(truth))>closed[0])&(truth[:,7]>.5))[0][0])
        frames=sorted({min(len(truth)-1,max(0,x)) for x in [60,release-24,release-8,release-1,release+4]})
        for frame in frames:
            save('status.json',dict(status='teacher_forced_inference',split=split_name,seed=int(entry['seed']),
                                   frame=frame,completed=len(reports),gpu_used=False))
            observation=dict(vision={'cam_head':{'color':head[frame,...,:3]},
                                     'cam_left_wrist':{'color':wrist[frame]}},
                state={'left_arm_joint_state':states[frame,:7], 'left_ee_joint_state':states[frame,7:8]},
                oracle_mask=(head[frame,...,3]>0).astype(np.uint8),
                additional_info={'episode_seed':int(entry['seed'])})
            model.reset();model.update_obs(observation);model.chunk_size=32
            model._action_query_index=frame//4
            start=time.monotonic();packed=model.get_action()
            predicted=np.stack([np.concatenate([x['left_arm_joint_state'],x['left_ee_joint_state']]) for x in packed])
            assert predicted.shape==(32,8) and np.isfinite(predicted).all()
            expected=truth[np.minimum(np.arange(frame,frame+32),len(truth)-1)]
            prefix_checks={}

            class CachedPolicy:
                def predict_action(self,_):return torch.from_numpy(predicted[None])

            model.policy=CachedPolicy()
            try:
                for chunk in [4,8,16,32]:
                    model.chunk_size=chunk;model._action_query_index=frame//4
                    rows=model.get_action()
                    array=np.stack([np.concatenate([x['left_arm_joint_state'],x['left_ee_joint_state']]) for x in rows])
                    np.testing.assert_array_equal(array,predicted[:chunk])
                    prefix_checks[str(chunk)]=True
            finally:model.policy=actual_policy
            opened=np.where(predicted[:,7]>.5)[0];gt_open=np.where(expected[:,7]>.5)[0]
            record=dict(split=split_name,seed=int(entry['seed']),source=entry['npz'],frame=frame,
                expert_release_frame=release,expert_first_open_offset=int(gt_open[0]) if len(gt_open) else None,
                predicted_first_open_offset=int(opened[0]) if len(opened) else None,
                first4_gripper_max=float(predicted[:4,7].max()),tail28_gripper_max=float(predicted[4:,7].max()),
                full_gripper_sequence=predicted[:,7].tolist(),expert_gripper_sequence=expected[:,7].tolist(),
                first4_arm_mae=float(np.abs(predicted[:4,:7]-expected[:4,:7]).mean()),
                full_arm_mae=float(np.abs(predicted[:,:7]-expected[:,:7]).mean()),
                prefix_contract_checks=prefix_checks,seconds=time.monotonic()-start)
            np.savez_compressed(OUT/f'{split_name}_seed{entry["seed"]}_f{frame}.npz',
                                predicted_action32=predicted,expert_action32=expected,robot_state=states[frame])
            reports.append(record);save('partial_report.json',dict(config=config,samples=reports))
            print(json.dumps(record),flush=True)
        del head,wrist,states,truth;gc.collect()
    report=dict(status='complete',checkpoint=checkpoint,checkpoint_sha256=sha(checkpoint),config=config,
        samples=reports,gpu_used=False,closed_loop_evaluation=False,
        live_evaluation_changed=False,
        caveats=['Teacher-forced raw expert observations, not original failed-rollout observations',
                 'CPU float32 diffusion samples are not bit-identical to GPU bf16 samples',
                 'Future gripper opening on one forecast does not prove a closed-loop chunk-length effect'])
    save('report.json',report);save('status.json',dict(status='complete',samples=len(reports),gpu_used=False))
    print('CPU_CHUNK_PROBE_COMPLETE',len(reports),flush=True)


if __name__=='__main__':main()
