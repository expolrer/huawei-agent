"""Task-stall evidence only; these signals never change actions or success."""
import json
import math
from pathlib import Path

from release_review_rules import derive_evaluator


def append_step(output, seed, **evidence):
    path=Path(output)/f'seed_{seed:06d}_step_evidence.jsonl'
    with path.open('a') as f:
        f.write(json.dumps(dict(seed=seed,**evidence))+'\n')


def stall_window(rows, length=100):
    if len(rows)<length:
        return dict(stalled=False,reason='insufficient_steps')
    rows=rows[-length:]
    held=sum(r['held'] for r in rows)/length
    placed=sum(r['placed'] for r in rows)/length
    origin=rows[0]['target_xyz']
    movement=max(math.dist(r['target_xyz'],origin) for r in rows)
    progress=rows[0]['target_distance_m']-min(r['target_distance_m'] for r in rows)
    stalled=held>=.9 and placed<=.1 and movement<=.02 and progress<.015
    return dict(stalled=stalled,window_steps=length,held_fraction=held,
                placed_fraction=placed,target_motion_m=movement,progress_to_basket_m=progress,
                reason='held_but_not_transporting' if stalled else 'no_held_transport_stall')


def derive_stall_evaluator(source):
    source=derive_evaluator(source)
    before='from release_review_rules import stop_decision\n'
    after=before+'from stall_diagnostic_metrics import append_step\n'
    if source.count(before)!=1:raise ValueError('Import anchor changed')
    source=source.replace(before,after)
    before='            success = bool(as_numpy(result_info["success"]).reshape(-1)[0])\n'
    after=before+('            append_step(args.output, seed, step=step+1, held=held, placed=placed,\n'
        '                        released=released, environment_success=success,\n'
        '                        target_xyz=actor.pose.sp.p.tolist(), basket_xyz=center.tolist(),\n'
        '                        target_distance_m=float(np.linalg.norm(actor.pose.sp.p-center)),\n'
        '                        gripper_command=float(grip[0]), max_body_drift=max_drift)\n')
    if source.count(before)!=1:raise ValueError('Step anchor changed')
    source=source.replace(before,after)
    compile(source,'eval_stall_v3.py','exec')
    return source


def planned_cases(seeds):
    if len(seeds)!=50 or len(set(seeds))!=50:raise ValueError('Expected fifty fixed validation seeds')
    cases=[]
    for subset,settings in [(seeds[:10],[(16,500),(8,500),(32,500),(4,1000)]),
                             (seeds[10:],[(16,500),(8,500),(32,500)])]:
        for chunk,horizon in settings:
            for seed in subset:
                cases.append(dict(seed=seed,chunk=chunk,horizon=horizon))
    return cases
