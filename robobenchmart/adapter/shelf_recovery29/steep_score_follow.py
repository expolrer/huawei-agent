"""Offline only. Consume the completed visual grid under its producer lock."""
import hashlib
import json
from pathlib import Path
import sys
from long_fine_score import candidates, score


def ordered(cases):
    return {k:sorted(v,key=lambda x:(-x[2],-x[0],abs(x[1]-56),x[1])) for k,v in cases.items()}


if __name__=='__main__':
    here=Path(__file__).resolve().parent
    assert __debug__ and Path.cwd()==here and sys.argv[1:] in (['--check'],['--score'])
    grid=here.parent/'longAngle29.MIwYjIsj'
    check=sys.argv[1]=='--check'
    raw=(grid/'screen.jsonl').read_bytes()
    cases=candidates(here.parent,check,steeper=True)
    queue=ordered(cases)
    assert all(sorted(queue[k])==sorted(v) for k,v in cases.items())
    assert len(queue['AmberLagerBottle',3])==13
    assert queue['AmberLagerBottle',3][0]==(.065,56,.025)
    if check:
        print('partial check',len(queue))
    else:
        assert not (grid/'screen.log').read_bytes()
        assert raw==(grid/'screen.jsonl').read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        with (here/'schedule.json').open('x') as file:
            json.dump(dict(source=digest,rows=[[c,i,*cfg] for (c,i),v in queue.items() for cfg in v],
                           motion_authorized=False),file)
        score(here.parent,queue)
        assert (grid/'screen.jsonl').read_bytes()==raw
        (here/'finished.sha256').write_text(hashlib.sha256((here/'screen.jsonl').read_bytes()).hexdigest())
