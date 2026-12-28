"""CPU-only visual/action review of completed episodes; never rerun a policy."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
from pathlib import Path
import json

import cv2
import numpy as np

ROOT = Path('/work/robot/robobenchmart-dexgraspvla')
GROUP = ROOT/'evaluations/five_weights_oracle10/scratch_latest_stars_oracle10'
OUT = ROOT/'audits/honey_stars_scratch_latest'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows = [json.loads(x) for x in (GROUP/'results_oracle.jsonl').read_text().splitlines() if x.strip()]
    report = []
    for row in rows:
        seed = row['seed']; stage = row.get('stage_evidence')
        with np.load(GROUP/f'seed_{seed:06d}_oracle_actions.npz',allow_pickle=False) as data:
            actions = data['full_actions']
        with np.load(GROUP/f'seed_{seed:06d}_oracle_audit_masks.npz',allow_pickle=False) as data:
            masks = data['masks']; steps = data['steps']
        assert np.array_equal(steps,np.arange(len(masks))) and len(masks)==len(actions)+1
        grip = actions[:,7]
        start = stage['confirmed_step'] if stage else 0
        after = grip[start+1:]
        raw = GROUP/f'seed_{seed:06d}_oracle.mp4'
        video = cv2.VideoCapture(str(raw))
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT)); assert count==len(masks)
        chosen = [max(0,start-12), min(count-1,start+20), min(count-1,300), count-1]
        canvas = np.full((2*550,2*1024,3),18,np.uint8)
        for position,frame in enumerate(chosen):
            video.set(cv2.CAP_PROP_POS_FRAMES,frame); ok,image=video.read(); assert ok
            h,w=image.shape[:2]
            for channel,offset in [(1,0),(2,w//2)]:
                ys,xs=np.nonzero(masks[frame,...,channel])
                if len(xs):
                    a=(round(xs.min()*w/512)+offset,round(ys.min()*h/256))
                    b=(round((xs.max()+1)*w/512)+offset,round((ys.max()+1)*h/256))
                    cv2.rectangle(image,a,b,(50,245,90),2)
            x=(position%2)*1024;y=(position//2)*550
            image=cv2.resize(image,(1024,512))
            canvas[y+38:y+550,x:x+1024]=image
            command=float(grip[min(frame,len(grip)-1)])
            cv2.putText(canvas,f'seed {seed} | F{frame} {frame/row["source_control_hz"]:.2f}s | grip command {command:.3f}',
                        (x+8,y+25),cv2.FONT_HERSHEY_SIMPLEX,.57,(240,240,240),1)
        video.release()
        sheet=OUT/f'seed_{seed}_head_wrist_timeline.jpg'
        ok,encoded=cv2.imencode('.jpg',canvas,[cv2.IMWRITE_JPEG_QUALITY,94]);assert ok
        sheet.write_bytes(encoded.tobytes())
        audits=[json.loads(x) for x in (GROUP/f'seed_{seed:06d}_oracle_target_audit.jsonl').read_text().splitlines() if x.strip()]
        visible=[a['selected']['iou'] for a in audits if a['selected']['iou'] is not None]
        report.append(dict(seed=seed,steps=len(actions),duration_seconds=len(actions)/row['source_control_hz'],
            lifted=row['verified_grasp_stage'],stage=stage,held_at_end=not row['grounded_target_released'],
            placed_at_end=row['grounded_target_placed'],environment_placed=row['is_obj_placed'],
            environment_success=row['environment_success'],robot_static=row['is_robot_static'],
            body_drift=row['max_body_drift'],gripper_final=float(grip[-1]),
            gripper_max_after_lift=float(after.max()) if len(after) and stage else None,
            open_command_steps_after_lift=int(np.sum(after>.5)) if stage else None,
            last_40_action_std=np.std(actions[-40:,:8],axis=0).tolist(),
            visible_mask_iou_min=min(visible) if visible else None,
            contact_sheet=str(sheet),sample_frames=chosen,
            rgb_video=str(GROUP/f'seed_{seed:06d}_oracle_rgb_30fps.mp4'),
            gt_video=str(GROUP/f'seed_{seed:06d}_oracle_gt_30fps.mp4')))
    (OUT/'audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'audit':str(OUT/'audit.json'),'episodes':len(report),'sheets':len(report),
                      'gpu_used':False,'policy_or_simulation_rerun':False},indent=2))


if __name__=='__main__':main()
