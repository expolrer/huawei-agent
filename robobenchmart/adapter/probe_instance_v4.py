"""CPU-only training-split segmentation calibration, isolated from live evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    os.nice(10)
    import numpy as np
    from PIL import Image
    import torch
    from segment_anything import sam_model_registry,SamPredictor
    from instance_grounding_v4 import InstanceGrounder,segment_instance
    from target_audit_metrics import mask_metrics
    from reference_candidates import propose,foreground_points
    from local_sam_grounding import segment_candidate
    torch.set_num_threads(2)
    root=args.project.resolve();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    sources={item:sorted((root/'audits/grounding_v3_20261023/train_rgb'/item).glob('*initial.npz'))
             for item in ['nivea','stars','nestle','slam']}
    sources['fanta']=sorted((root/'evaluations/remaining_items_s60_w15_20261027/grounding/train/fanta').glob('*initial.npz'))
    catalog=root/'assets/remaining_items_catalog_20261027'
    if not all(sources.values()):raise ValueError('Missing training probes for an item')
    (output/'status.json').write_text(json.dumps(dict(status='loading_cpu_sam',expected=sum(map(len,sources.values())),gpu_used=False)))
    model=sam_model_registry['vit_h'](checkpoint=str(Path.home()/'robot/dexgraspvla/assets/full_pipeline_weights/sam_vit_h_4b8939.pth'))
    model.to('cpu').eval();predictor=SamPredictor(model);grounder=InstanceGrounder()
    results=output/'results.jsonl';done=set()
    if results.exists():done={json.loads(x)['source'] for x in results.read_text().splitlines() if x.strip()}
    for item in ['fanta','nivea','stars','nestle','slam']:
        paths=sources[item]
        templates=[np.asarray(Image.open(p)) for p in sorted(catalog.glob(f'{item}_reference*_template.png'))]
        reference=np.asarray(Image.open(catalog/f'{item}_reference.png').convert('RGB'))
        for path in paths:
            if str(path) in done:continue
            with np.load(path,allow_pickle=False) as d:
                if str(d['split'])!='train':raise ValueError('Calibration must never read validation probes')
                rgb=d['rgb'];point=d['gripper_pixel'];truth=d['segmentation']==int(d['selected_id'])
            result=dict(item=item,source=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),split='train',sku_vlm_tested=False)
            baseline_mask=None
            old_candidates=propose(rgb,templates)
            if old_candidates:
                def old_rank(candidate):
                    bounds=np.asarray(candidate['bbox'])
                    nearest=np.maximum(bounds[:2],np.minimum(point,bounds[2:]))
                    return np.linalg.norm(nearest-point)+candidate['rgb_distance']*rgb.shape[1]*.5
                old=min(old_candidates,key=old_rank)
                try:
                    with torch.inference_mode():
                        baseline_mask=segment_candidate(predictor,rgb,old['bbox'],foreground_points(templates[old['template_index']],old['bbox']))
                    result['baseline_metric']=mask_metrics(baseline_mask,truth)
                except ValueError as exc:result['baseline_error']=repr(exc)
            try:
                if item=='fanta':
                    proposal=grounder.locate_candidates(rgb,item,reference,templates,point,verify_sku=False)
                    h,w=rgb.shape[:2];box=np.asarray(proposal['bbox_2d'])*[w,h,w,h]/1000
                    with torch.inference_mode():mask=segment_instance(predictor,rgb,box,proposal['foreground_points'],proposal['negative_points'])
                else:
                    proposal=dict(strategy='unchanged_v3_frontend',reason='Scope repair to Fanta instance confusion')
                    if baseline_mask is None:raise ValueError('Baseline SAM did not produce a mask')
                    mask=baseline_mask
                metric=mask_metrics(mask,truth)
                result.update(status='completed',metric=metric,proposal=proposal,passed=(metric.get('iou') or 0)>=.5)
            except (ValueError,RuntimeError) as exc:result.update(status='abstained',error=repr(exc),passed=False)
            with results.open('a') as f:f.write(json.dumps(result)+'\n')
            done.add(str(path));all_rows=[json.loads(x) for x in results.read_text().splitlines() if x.strip()]
            status=dict(status='running',completed=len(all_rows),expected=sum(map(len,sources.values())),
                        passed=sum(x['passed'] for x in all_rows),gpu_used=False,validation_used=False,
                        per_item={key:dict(completed=sum(x['item']==key for x in all_rows),passed=sum(x['item']==key and x['passed'] for x in all_rows)) for key in sources})
            (output/'status.json').write_text(json.dumps(status,indent=2));print(json.dumps(status),flush=True)
    all_rows=[json.loads(x) for x in results.read_text().splitlines() if x.strip()]
    status=dict(status='complete',completed=len(all_rows),expected=sum(map(len,sources.values())),
                passed=sum(x['passed'] for x in all_rows),gpu_used=False,validation_used=False,
                per_item={key:dict(completed=sum(x['item']==key for x in all_rows),passed=sum(x['item']==key and x['passed'] for x in all_rows)) for key in sources})
    status['ready_for_closed_loop_pilot']=all(x['passed'] for x in all_rows)
    status['limitation']='Training initial frames only; VLM identity and temporal tracking require a separate closed-loop pilot'
    (output/'status.json').write_text(json.dumps(status,indent=2))


if __name__=='__main__':main()
