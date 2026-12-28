"""Build local plots and a compact numerical summary from read-only audit evidence."""
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


root=Path(__file__).parent/'training_history_audit'
curves=json.loads((root/'server56_learning_curves.json').read_text())
history=json.loads((root/'server32_evidence.json').read_text())
data=json.loads((root/'data_action_audit.json').read_text())
identity=json.loads((root/'checkpoint_identity_audit.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
for ax,variant,color in zip(axes,['scratch','warm'],['#126b65','#b54628']):
    old={}
    for name,log in history['logs'].items():
        if f'multi5_{variant}150_v1' in name:
            for row in log['validation']:
                old[row['epoch']]=row['val_loss']
    recent=curves[f'/ssd/force/outputs/continuation/{variant}/rank0.jsonl']['validation']
    ax.plot(list(old),list(old.values()),'o--',color='#777777',label='Server32, batch 2')
    ax.plot([r['epoch'] for r in recent],[r['loss'] for r in recent],'-o',color=color,
            label='Server56, two ranks (batch 8/rank)')
    ax.set(title=variant.capitalize()+' validation diffusion loss',xlabel='Logged epoch index (zero-based)',ylabel='Validation loss')
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
fig.suptitle('Latest is not necessarily best: no closed-loop success model selection',fontsize=12)
fig.savefig(root/'validation_loss_history.png',dpi=160)
plt.close(fig)
summary=dict(checkpoint_identity=identity,datasets={},evaluation={})
for item,splits in data['datasets'].items():
    summary['datasets'][item]={}
    for split,entry in splits.items():
        checks=entry['episode_checks']
        summary['datasets'][item][split]=dict(episodes=entry['episodes'],frames=entry['frames'],
            all_actions_states_mapping_exact=all(x['source_actions_exact'] and x['source_states_exact'] and x['full_action_mapping_exact'] for x in checks),
            all_replay_reports_verified=all(x['replay_verified'] and x['replay_success'] for x in checks),
            all_end_open=all(x['grip_end']==1 for x in checks),
            all_final_30_actions_open=all(x['last30_open_frames']==30 for x in checks),
            all_have_close_to_open_transition=all(x['opening_transitions'] for x in checks),
            train_validation_seed_overlap=entry['train_validation_seed_overlap'])
evalroot=Path(__file__).parent/'evaluation_previews/oracle_controller_check10'
for group,rows in data['evaluation'].items():
    original=[json.loads(x) for x in (evalroot/group/'results_oracle.jsonl').read_text().splitlines() if x]
    summary['evaluation'][group]=dict(completed=len(rows),environment_success=sum(x['success'] for x in rows),
        designated_grasp_place_released=sum(x['success'] and x['grounded_target_grasped'] and x['grounded_target_placed'] and x['grounded_target_released'] for x in original),
        stop_classes=dict(Counter(x['stop_class'] for x in rows)),
        limitation='Stop classes reconstructed from result fields and pinned source; terminated/truncated values were not separately logged.')
(root/'audit_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(root/'validation_loss_history.png')
print(root/'audit_summary.json')
