"""Inspect actual train/validation arrays and recorded controller actions on CPU."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
import zarr

root=Path('/work/robot/robobenchmart-dexgraspvla')
output={'datasets':{},'evaluation':{}}
for item in ['fanta','nivea','stars','nestle','slam']:
    folder=root/'data'/('fanta_100' if item=='fanta' else item+'_75')
    manifest=json.loads((folder/'split_manifest.json').read_text())
    output['datasets'][item]={}
    for split,count in [('train',50 if item=='fanta' else 25),('validation',50)]:
        dataset=zarr.open_group(str(folder/f'{"train" if split=="train" else "val"}_{count}.zarr'),mode='r')
        actions=dataset['data/action'][:]
        states=dataset['data/robot_state'][:]
        ends=dataset['meta/episode_ends'][:]
        starts=np.r_[0,ends[:-1]]
        episodes=manifest[split]['episodes']
        seeds=dataset.attrs['episode_seeds']
        checks=[]
        for start,end,seed in zip(starts,ends,seeds):
            entry=next(x for x in episodes if x['seed']==seed)
            replay=json.loads(Path(entry['report']).read_text())
            with np.load(entry['npz'],allow_pickle=False) as data:
                action=data['action']
                state=data['robot_state']
                same_actions=bool(np.array_equal(action,actions[start:end]))
                same_states=bool(np.array_equal(state,states[start:end]))
                full=data['full_actions']
                arm_and_grip_exact=bool(np.array_equal(full[:,:8],action))
                fixed_body_commands=float(np.max(np.abs(full[:,8:11]-full[0,8:11])))
                base_commands=float(np.abs(full[:,11:]).max())
            grip=actions[start:end,7]
            changes=np.flatnonzero(np.diff(grip)>1)
            checks.append(dict(seed=int(seed),frames=int(end-start),replay_verified=replay.get('verified'),
                replay_success=replay.get('success'),initial_mask_iou=replay.get('initial_mask_iou'),
                source_actions_exact=same_actions,source_states_exact=same_states,full_action_mapping_exact=arm_and_grip_exact,
                fixed_body_command_error=fixed_body_commands,base_command_max=base_commands,
                grip_min=float(grip.min()),grip_max=float(grip.max()),grip_end=float(grip[-1]),
                opening_transitions=changes.tolist(),last30_open_frames=int(np.sum(grip[-30:]>0.5)),
                source=entry['npz'],max_body_drift=entry['attempt'].get('max_body_drift')))
        output['datasets'][item][split]=dict(frames=len(actions),episodes=len(ends),
            keys_shapes={k:list(dataset['data'][k].shape) for k in dataset['data']},
            attrs=dict(dataset.attrs),finite_actions=bool(np.isfinite(actions).all()),
            finite_states=bool(np.isfinite(states).all()),action_min=actions.min(0).tolist(),
            action_max=actions.max(0).tolist(),state_min=states.min(0).tolist(),state_max=states.max(0).tolist(),
            grip_values=np.unique(actions[:,7]).tolist(),episode_checks=checks,
            train_validation_seed_overlap=sorted(set(x['seed'] for x in manifest['train']['episodes']) &
                                               set(x['seed'] for x in manifest['validation']['episodes'])))
evaluation=root/'evaluations/oracle_controller_check10'
for group in sorted(evaluation.glob('*_oracle10')):
    rows=[json.loads(x) for x in (group/'results_oracle.jsonl').read_text().splitlines() if x]
    result=[]
    for row in rows:
        with np.load(group/f"seed_{row['seed']:06d}_oracle_actions.npz",allow_pickle=False) as data:
            actions=data['full_actions']
        g=actions[:,7]
        result.append(dict(seed=row['seed'],steps=row['steps'],success=row['success'],
            placed=row['grounded_target_placed'],released=row['grounded_target_released'],
            grasped=row['grounded_target_grasped'],body_lock_valid=row['body_lock_valid'],
            stop_class='body_drift' if not row['body_lock_valid'] else ('horizon' if row['steps']==500 else 'environment_or_wrapper_termination'),
            grip_first=float(g[0]),grip_final=float(g[-1]),grip_final20_mean=float(g[-20:].mean()),
            grip_open_fraction=float(np.mean(g>.5)),last20_arm_step_mean=float(np.mean(np.linalg.norm(np.diff(actions[-21:,:7],axis=0),axis=1))),
            body_command_variation=float(np.abs(actions[:,8:11]-actions[0,8:11]).max()),
            base_command_max=float(np.abs(actions[:,11:]).max())))
    output['evaluation'][group.name]=result
print(json.dumps(output,indent=2))
