"""One live order, two independently initialized physical scenes."""
import sys, json, os, subprocess as sp, hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
out=Path(sys.argv[1]).resolve()
out.mkdir()
def run(script,*args,**settings):
    sp.run([sys.executable,'-Bu',here/script,*args],env=dict(os.environ,**settings),check=True,cwd=here)
run('planner.py',sys.argv[2],out/'order',PYTHONPATH=str(here/'deps'),HF_HOME=str(here/'cache'),HF_HUB_OFFLINE='1')
plan=out/'order/tasks.json'
digest=hashlib.sha256(plan.read_bytes()).hexdigest()
result={}
for state in ['fallen','upright']:
    run('fixture_test.py',out/state,state,DISPATCH_FILE=str(plan))
    if hashlib.sha256(plan.read_bytes()).hexdigest()!=digest: raise RuntimeError('order changed')
    decision=json.loads((out/state/'decision.json').read_bytes())
    print(state,decision,flush=True)
    if decision['count']!=108 or decision['observed']!=state or decision['skill']!={'fallen':'recover_and_carry','upright':'depth_pick'}[state]:
        raise RuntimeError('routing mismatch')
    result[state]=decision
(out/'routes.json').write_text(json.dumps(dict(plan_sha256=digest,first_slot_routes=result),indent=2))
