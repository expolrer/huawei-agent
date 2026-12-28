"""Rerender recorded demonstrations to audit masks; no model policy is executed."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args();root=args.root.resolve();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    import cv2
    import gymnasium as gym
    import numpy as np
    rbm=Path.home()/'robot/RoboBenchMart';sys.path.insert(0,str(rbm));os.chdir(rbm)
    import dsynth.envs
    import dsynth.robots
    from collect_fixed_arm import HEAD_CAMERA,WRIST_CAMERA,arm_state,arm_joint_names,as_numpy
    from audit_training_masks import PRODUCTS
    tasks=[]
    for item in PRODUCTS:
        manifest=json.loads((root/'data'/('fanta_100' if item=='fanta' else item+'_75')/'split_manifest.json').read_text())
        for entry in manifest['train']['episodes']:
            tasks.append((item,entry,manifest.get('train_scene_dir',str(rbm/'demo_envs/pick_to_basket'))))
    # Interleave items so initial evidence covers all five before the full audit finishes.
    tasks=sorted(tasks,key=lambda x:(x[1]['seed']%25,list(PRODUCTS).index(x[0]),x[1]['seed']))
    tasks=tasks[args.shard::args.shards]
    if args.limit:tasks=tasks[:args.limit]
    done=[]
    for item,entry,default_scene in tasks:
        seed=int(entry['seed']);record=output/f'{item}_{seed:06d}.json'
        if record.exists():
            prior=json.loads(record.read_text())
            if prior.get('status')=='complete':done.append(prior);continue
        frames_path=output/f'{item}_{seed:06d}_frames.jsonl'
        if frames_path.exists():raise RuntimeError('Partial replay audit exists; preserve before a new attempt')
        env=None
        try:
            with np.load(entry['npz'],allow_pickle=False) as data:
                env_id=str(data['env_id']) if 'env_id' in data else PRODUCTS[item][0]
                scene=str(data['scene_dir']) if 'scene_dir' in data else default_scene
                head=data['head_rgbm'];wrist=data['wrist_rgb'];states=data['robot_state'];actions=data['full_actions']
                setup=data['setup_actions']
                actor_name=str(data['target_actor']) if 'target_actor' in data else entry['attempt']['target_actor']
                source_id=int(data['instance_id'])
            env=gym.make(env_id,robot_uids='ds_fetch_basket',config_dir_path=scene,num_envs=1,
                         control_mode='pd_joint_pos',sim_backend='cpu',render_backend=f'cuda:{args.gpu}',
                         render_mode='rgb_array',obs_mode='rgb+segmentation',parallel_in_single_scene=False)
            obs,_=env.reset(seed=seed,options={'reconfigure':True})
            for command in setup:obs,*_=env.step(command)
            base=env.unwrapped;actor=base.actors['products'][actor_name]
            replay_id=int(as_numpy(actor.per_scene_id).reshape(-1)[0]);names=arm_joint_names(base)
            initial_pose=np.asarray(actor.pose.sp.p).copy();max_movement=0.;held_frames=0
            stats=[];previews=[];sample_indices=set(np.linspace(0,len(actions)-1,5,dtype=int).tolist())
            with frames_path.open('x') as f:
                for t,command in enumerate(actions):
                    sensor=obs['sensor_data'];rgb=as_numpy(sensor[HEAD_CAMERA]['rgb'])[0].astype(np.uint8)
                    truth=as_numpy(sensor[HEAD_CAMERA]['segmentation'])[0,:,:,0]==replay_id
                    saved=head[t,...,3].astype(bool)
                    if truth.shape!=saved.shape:raise ValueError('Replay camera and saved mask shapes differ')
                    intersection=int(np.logical_and(saved,truth).sum());union_mask=np.logical_or(saved,truth)
                    union=int(union_mask.sum());iou=intersection/union if union else None
                    rgb_error=np.abs(rgb.astype(np.float32)-head[t,...,:3].astype(np.float32))/255
                    roi_error=float(rgb_error[union_mask].mean()) if union else None
                    state_error=float(np.max(np.abs(arm_state(base,names)-states[t])))
                    held=bool(as_numpy(base.agent.is_grasping(actor)).reshape(-1)[0]);held_frames+=held
                    max_movement=max(max_movement,float(np.linalg.norm(np.asarray(actor.pose.sp.p)-initial_pose)))
                    row=dict(frame=t,iou=iou,saved_area=int(saved.sum()),replay_area=int(truth.sum()),
                             rgb_mean_abs_error=float(rgb_error.mean()),roi_rgb_mean_abs_error=roi_error,
                             state_max_abs_error=state_error,held_designated_target=held,
                             possible_label_error=bool(iou is not None and iou<.9 and state_error<1e-4
                                                       and roi_error is not None and roi_error<=1/255))
                    stats.append(row);f.write(json.dumps(row)+'\n')
                    if t in sample_indices:
                        image=rgb.copy();image[saved]=(image[saved]*.5+np.array([255,215,0])*.5).astype(np.uint8)
                        contours,_=cv2.findContours(truth.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(image,contours,-1,(0,255,0),1)
                        wrist_image=as_numpy(sensor[WRIST_CAMERA]['rgb'])[0].astype(np.uint8)
                        wrist_truth=as_numpy(sensor[WRIST_CAMERA]['segmentation'])[0,:,:,0]==replay_id
                        wc,_=cv2.findContours(wrist_truth.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(wrist_image,wc,-1,(0,255,0),1)
                        pair=cv2.cvtColor(np.hstack([image,cv2.resize(wrist_image,(rgb.shape[1],rgb.shape[0]))]),cv2.COLOR_RGB2BGR)
                        panel=np.zeros((pair.shape[0]+44,pair.shape[1],3),np.uint8);panel[44:]=pair
                        label=f'{item} seed {seed} F{t} | IoU {iou:.3f}' if iou is not None else f'{item} seed {seed} F{t} | target invisible'
                        cv2.putText(panel,label,(8,17),cv2.FONT_HERSHEY_SIMPLEX,.43,(240,240,240),1)
                        cv2.putText(panel,'yellow: saved train mask; green: rerendered target',(8,35),cv2.FONT_HERSHEY_SIMPLEX,.4,(240,240,240),1)
                        previews.append(panel)
                    obs,*_=env.step(command)
            if previews:cv2.imwrite(str(output/f'{item}_{seed:06d}_contact.jpg'),np.hstack(previews))
            visible=[x for x in stats if max(x['saved_area'],x['replay_area'])>=15]
            result=dict(status='complete',item=item,seed=seed,source=entry['npz'],actor=actor_name,source_instance_id=source_id,
                        replay_instance_id=replay_id,frames=len(stats),visible_frames=len(visible),
                        mean_visible_iou=float(np.mean([x['iou'] for x in visible])) if visible else None,
                        min_visible_iou=min((x['iou'] for x in visible),default=None),
                        visible_frames_iou_below_0_9=sum(x['iou']<.9 for x in visible),
                        possible_label_error_frames=sum(x['possible_label_error'] for x in stats),
                        max_state_error=max(x['state_max_abs_error'] for x in stats),
                        max_target_movement_m=max_movement,held_designated_frames=held_frames,
                        policy_model_used=False,training_data_changed=False,
                        limitation='Physics/render replay divergence is not automatically a wrong training label')
            record.write_text(json.dumps(result,indent=2)+'\n');done.append(result)
            print(json.dumps(result),flush=True)
        except Exception as exc:
            result=dict(status='error',item=item,seed=seed,error=repr(exc),traceback=traceback.format_exc())
            record.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True);raise
        finally:
            if env is not None:env.close()
        (output/f'shard{args.shard}_status.json').write_text(json.dumps(dict(status='running',completed=len(done),expected=len(tasks)),indent=2))
    (output/f'shard{args.shard}_status.json').write_text(json.dumps(dict(status='complete',completed=len(done),expected=len(tasks)),indent=2))


if __name__=='__main__':main()
