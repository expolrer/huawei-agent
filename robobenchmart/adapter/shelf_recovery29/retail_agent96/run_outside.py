"""Single order, one simulator lifetime, annotated partial video even if the episode stops."""
import json,os,sys,subprocess
from pathlib import Path
home=Path(__file__).resolve().parent
folder=Path(sys.argv[1]).resolve()
folder.mkdir()
order=folder/'order'
cmd=[sys.executable,'-Bu']
subprocess.run(cmd+['planner.py',sys.argv[2],order],cwd=home,check=True,
               env=dict(os.environ,PYTHONPATH=str(home/'deps'),HF_HOME=str(home/'cache'),HF_HUB_OFFLINE='1'))
tasks=json.loads((order/'tasks.json').read_bytes())
if [j['slot'] for j in tasks]!=['3-7-1','3-7-2','4-8-1']:raise ValueError('unexpected manifest for this simulation')
sim=folder/'episode'
try:
    subprocess.run(cmd+['chain_outside.py',sim],cwd=home,check=True,
                   env=dict(os.environ,ORDER_FILE=str(order/'tasks.json')))
finally:
    if (sim/'scene.mp4').exists() and (sim/'frames.jsonl').stat().st_size:
        subprocess.run(cmd+['annotate_order.py',sim,order],cwd=home,check=True)
