"""Read-only instance-mask audits of completed, fixed-seed evaluation groups."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_group(root, name, seeds, include_partial=False):
    group = root / name
    mode = name.rsplit('_', 1)[-1][:-2]
    results = group / f'results_{mode}.jsonl'
    if not results.exists():
        return None
    rows = [json.loads(line) for line in results.read_text().splitlines() if line.strip()]
    if not rows or (len(rows) != 50 and not include_partial):
        return None
    assert len({x['seed'] for x in rows}) == len(rows) and {x['seed'] for x in rows} <= set(seeds)
    target = root / 'audits' / name
    target.mkdir(parents=True, exist_ok=True)
    identity = dict(results_sha256=sha(results), protocol_sha256=sha(root/'protocol.json'), auditor_sha256=sha(Path(__file__)))
    report_path = target / 'mask_audit.json'
    if report_path.exists():
        prior = json.loads(report_path.read_text())
        if prior.get('source_identity') == identity:
            return prior
        backup = target / ('mask_audit_' + prior['source_identity']['results_sha256'][:12] + '.json')
        if not backup.exists():
            backup.write_bytes(report_path.read_bytes())
    episodes = []
    for row in rows:
        seed = row['seed']
        audit = group / f'seed_{seed:06d}_{mode}_target_audit.jsonl'
        frames = [json.loads(x) for x in audit.read_text().splitlines() if x.strip()] if audit.exists() else []
        initial = frames[0] if frames else {}
        selected = initial.get('selected', {})
        best = initial.get('sku_best_instance', {})
        visible = [x['selected'] for x in frames if x.get('selected', {}).get('target_area', 0) >= 15]
        bad = [x for x in visible if (x.get('iou') or 0) < .25 or (x.get('precision') or 0) < .6]
        initialized = not initial.get('initialization_failed', True)
        initial_pass = initialized and (selected.get('iou') or 0) >= .5
        best_pass = initialized and (best.get('iou') or 0) >= .5
        episodes.append(dict(seed=seed, environment_success=row.get('success') is True,
                             strict_success=row.get('verified_full_success') is True,
                             designated_initial_iou=selected.get('iou'), best_sku_initial_iou=best.get('iou'),
                             designated_initial_pass=initial_pass, best_sku_initial_pass=best_pass,
                             initial_prediction_missing=selected.get('prediction_missing', True),
                             initial_designated_target_area=selected.get('target_area', 0),
                             possible_same_sku_instance_mismatch=best_pass and not initial_pass,
                             visible_designated_frames=len(visible), bad_visible_designated_frames=len(bad),
                             designated_mask_audit_pass=bool(initial_pass and visible and not bad),
                             missing_or_incomplete_audit=len(frames) != row.get('steps', -2) + 1,
                             body_lock_valid=row.get('body_lock_valid'), status=row.get('status'),
                             grounded_target_grasped=row.get('grounded_target_grasped'),
                             grounded_target_lifted=row.get('grounded_target_lifted'),
                             grounded_target_placed=row.get('grounded_target_placed'),
                             grounded_target_released=row.get('grounded_target_released')))
    environment_successes = sum(x['environment_success'] for x in episodes)
    report = dict(group=name, source_identity=identity, episodes=episodes, total=len(rows),expected=50,complete=len(rows)==50,
                  environment_successes=environment_successes, environment_success_rate=environment_successes/len(rows),
                  strict_successes=sum(x['strict_success'] for x in episodes),
                  initial_designated_pass=sum(x['designated_initial_pass'] for x in episodes),
                  initial_best_sku_pass=sum(x['best_sku_initial_pass'] for x in episodes),
                  possible_same_sku_instance_mismatch=sum(x['possible_same_sku_instance_mismatch'] for x in episodes),
                  all_frame_designated_mask_pass=sum(x['designated_mask_audit_pass'] for x in episodes),
                  incomplete_audits=sum(x['missing_or_incomplete_audit'] for x in episodes),
                  low_success_pipeline_review_required=len(rows)==50 and environment_successes<25,
                  pipeline_review_status='partial_group_stopped_by_user' if len(rows)!=50 else 'pending_code_and_failure_video_review' if environment_successes<25 else 'not_triggered',
                  mask_status='pass' if all(x['designated_mask_audit_pass'] for x in episodes) else 'issues_detected',
                  truth_use='read-only audit; no corrections, replacements or reruns of policy failures',
                  thresholds=dict(initial_iou=.5, visible_target_area=15, visible_iou=.25, visible_precision=.6),
                  official_score=False)
    make_preview(group, mode, rows[:6], target/'initial_mask_contact_sheet.jpg')
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    return report


def make_preview(group, mode, rows, path):
    import cv2
    import numpy as np
    canvas = np.zeros((3*580, 2*512, 3), np.uint8)
    for index, row in enumerate(rows):
        p = group/f"seed_{row['seed']:06d}_{mode}_target_initial.npz"
        if not p.exists():
            continue
        with np.load(p, allow_pickle=False) as d:
            image = cv2.cvtColor(d['rgb'], cv2.COLOR_RGB2BGR)
            predicted = d['mask'].astype(np.uint8)
            truth = (d['segmentation'] == int(d['selected_id'])).astype(np.uint8)
        for mask, color in [(truth, (60,230,60)), (predicted, (0,220,255))]:
            contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image,contours,-1,color,1)
        panel = np.zeros((580,512,3),np.uint8)
        panel[68:] = cv2.resize(image,(512,512),interpolation=cv2.INTER_NEAREST)
        initial = row.get('initial_target_audit', {})
        iou = initial.get('selected',{}).get('iou')
        metric = initial.get('selected', {})
        label = (f'{iou:.3f}' if iou is not None else 'prediction missing'
                 if metric.get('prediction_missing') else 'target not visible'
                 if metric.get('target_area', 0) == 0 else 'undefined')
        cv2.putText(panel,f"seed {row['seed']} | designated IoU {label}",
                    (8,24),cv2.FONT_HERSHEY_SIMPLEX,.53,(240,240,240),1)
        cv2.putText(panel,'yellow: policy mask; green: designated GT audit',
                    (8,49),cv2.FONT_HERSHEY_SIMPLEX,.46,(240,240,240),1)
        y,x = index//2*580,index%2*512
        canvas[y:y+580,x:x+512] = panel
    assert cv2.imwrite(str(path),canvas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--include-partial',action='store_true')
    args = parser.parse_args()
    root=args.output.resolve()
    protocol=json.loads((root/'protocol.json').read_text())
    reports=[]
    for variant in ['scratch','warm']:
        for item,spec in protocol['items'].items():
            for mode in ['auto','oracle']:
                report=audit_group(root,f'{variant}_{item}_{mode}50',spec['seeds'],args.include_partial)
                if report:
                    reports.append({k:v for k,v in report.items() if k not in ['episodes','source_identity']})
    (root/'audits').mkdir(exist_ok=True)
    (root/'audits/audit_index.json').write_text(json.dumps(reports,indent=2)+'\n')
    print(json.dumps(reports))


if __name__=='__main__':
    main()
