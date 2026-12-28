"""Read checkpoint sidecars, pinned configuration and complete training curves."""
from pathlib import Path
import json

root=Path('/ssd/force')
control=root/'control/restart_window'
report=dict(window=json.loads((control/'status.json').read_text()),variants={})
for variant,folder in [('scratch','scratch_restart'),('warm','warm_resume')]:
    output=root/'outputs'/folder
    rows=[json.loads(x) for x in (output/'rank0.jsonl').read_text().splitlines() if x]
    train=[x for x in rows if x['event']=='train']
    snapshots=[]
    for checkpoint in sorted(output.glob('*.ckpt')):
        name=checkpoint.stem
        sidecar=output/('progress.json' if name=='latest' else name+'_progress.json')
        record=dict(path=str(checkpoint),bytes=checkpoint.stat().st_size,
            progress=json.loads(sidecar.read_text()) if sidecar.exists() else None)
        if name=='best_val':record['selection']=json.loads((output/'best_validation.json').read_text())
        snapshots.append(record)
    report['variants'][variant]=dict(checkpoints=snapshots,restored=rows[0],
        first_training=train[0],latest_training=train[-1],last_event=rows[-1],
        validations=[x for x in rows if x['event']=='validation'],
        best_validation=json.loads((output/'best_validation.json').read_text()),
        policy_config=json.loads((root/'deployment'/variant/'config.json').read_text())['policy'],
        source_training_config=(root/'snapshots/baseline'/variant/'config.yaml').read_text(),
        log_rows=len(rows))
print(json.dumps(report,indent=2))
