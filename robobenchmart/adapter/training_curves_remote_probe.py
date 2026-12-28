from pathlib import Path
import json

out={}
for path in Path('/ssd/force/outputs/continuation').glob('*/rank*.jsonl'):
    rows=[json.loads(x) for x in path.read_text().splitlines() if x]
    train=[x for x in rows if x['event']=='train']
    out[str(path)]=dict(first=rows[0],last=rows[-1],
        validation=[x for x in rows if x['event']=='validation'],
        train_first_last=[train[0],train[-1]],count=len(rows))
print(json.dumps(out,indent=2))
