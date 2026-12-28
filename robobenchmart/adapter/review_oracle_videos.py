"""Make chronological visual review sheets, without changing evaluation results."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--evaluation',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    inventory=[]
    for group in sorted(args.evaluation.glob('*_oracle10')):
        rows=[json.loads(line) for line in (group/'results_oracle.jsonl').read_text().splitlines() if line.strip()]
        selected=[r for r in rows if r.get('grounded_target_grasped')]
        if '_fanta_' in group.name:
            selected=[next(r for r in selected if r.get('verified_full_success'))]
        for row in selected:
            seed=row['seed'];name=f'{group.name}_seed{seed}'
            raw=group/f'seed_{seed:06d}_oracle.mp4'
            video=group/f'seed_{seed:06d}_oracle_rgb_30fps.mp4'
            capture=cv2.VideoCapture(str(raw));count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if not count:raise ValueError('Unreadable video '+str(raw))
            with np.load(group/f'seed_{seed:06d}_oracle_audit_masks.npz',allow_pickle=False) as data:
                masks=data['masks'];steps=data['steps']
            if len(masks)!=count or not np.array_equal(steps,np.arange(count)):
                raise ValueError('Audit/video frame alignment mismatch')
            chosen=set(np.linspace(0,count-1,8,dtype=int).tolist())
            event=row.get('stage_evidence')
            if event:
                t=event['confirmed_step']
                chosen.update(max(0,min(count-1,t+offset)) for offset in [-10,0,10,30,60,120])
            chosen=sorted(chosen)
            pages=[]
            for page in range((len(chosen)+7)//8):
                indices=chosen[page*8:(page+1)*8]
                canvas=np.full((4*282,2*512,3),20,np.uint8)
                for position,t in enumerate(indices):
                    capture.set(cv2.CAP_PROP_POS_FRAMES,t);ok,image=capture.read()
                    if not ok:raise ValueError('Frame read failed')
                    # Green boxes are simulator target annotations for visual audit only.
                    h,w=image.shape[:2]
                    for channel,offset in [(1,0),(2,w//2)]:
                        ys,xs=np.nonzero(masks[t,...,channel])
                        if len(xs):
                            p1=(round(xs.min()*w/512)+offset,round(ys.min()*h/256))
                            p2=(round((xs.max()+1)*w/512)+offset,round((ys.max()+1)*h/256))
                            cv2.rectangle(image,p1,p2,(50,245,90),2)
                    image=cv2.resize(image,(512,256),interpolation=cv2.INTER_AREA)
                    x=(position%2)*512;y=(position//2)*282
                    canvas[y+26:y+282,x:x+512]=image
                    cv2.putText(canvas,f'F{t}  {t/row["source_control_hz"]:.2f}s | head / wrist',
                                (x+6,y+18),cv2.FONT_HERSHEY_SIMPLEX,.45,(240,240,240),1)
                dest=args.output/f'{name}_page{page+1}.jpg'
                if not cv2.imwrite(str(dest),canvas,[cv2.IMWRITE_JPEG_QUALITY,94]):raise IOError(str(dest))
                pages.append(str(dest))
            capture.release()
            inventory.append(dict(id=name,group=group.name,seed=seed,result=row,video=str(video),
                    raw_video=str(raw),frames=count,duration_seconds=count/row['source_control_hz'],
                    reviewed_frame_indices=chosen,contact_sheets=pages,
                    annotation='simulator GT head/wrist boxes for visual review, not automatic predictions'))
    (args.output/'inventory.json').write_text(json.dumps(inventory,indent=2))
    print(json.dumps(dict(candidates=len(inventory),sheets=sum(len(x['contact_sheets']) for x in inventory))))


if __name__=='__main__':main()
