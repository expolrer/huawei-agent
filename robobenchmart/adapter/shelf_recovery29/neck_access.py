"""Score entry and withdrawal on both sides of every archived eligible fixture."""
from pathlib import Path
import hashlib
import json
import os
import sys

here = Path(__file__).resolve().parent
base = here.parent
src = base / "longSplitPlan29.tvwEx5OA"
assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == "" and Path.cwd() == base
sys.path.insert(1, str(src))
from neck_access_arm import evaluate_arm
from audit_multi_pose import checked, sources
from long_tilt_screen import inputs, schedule, bilateral
from audit_long_bands import sides
from audit_fine_scores import stages
from recovery import Rejected

sources(src, "699e5b7b83852ecdb57a52f3aeda19e550318e1a57fee63813096142c6e890f4")
raw = checked(base/"sakeAngleDepth29.KTIejsyl/screen.log",
              "634c855f241e9d61bce3d63d1c27744a082a01db64ce803dcb59189e298b2093")
rows = [json.loads(x) for x in raw.splitlines() if x.startswith(b'{"case":')]
assert len(rows) == 144
fixtures = [r for r in schedule(base) if r['case'] in ('SakeBottle','AmberLagerBottle')]
assert len(fixtures) == 10
grid = [(a,t,d) for d in (22.5,23.5) for a in (56.5,56) for t in (-6,-4)]
print(json.dumps(dict(grid=grid, fixtures=[(r['case'],r['index'],r['eligible']) for r in fixtures],
                      arm_commands=0, source=hashlib.sha256((here/'neck_access_arm.py').read_bytes()).hexdigest())),flush=True)
for row in fixtures:
    if not row['eligible']:
        print(json.dumps(dict(case=row['case'],index=row['index'],skipped='initial hazard',
                              contact=row['contact'],below=row['below'],motion_authorized=False)),flush=True)
        continue
    folder,assets,t,obs=inputs(base,row)
    for angle,tilt,depth in grid:
        prior,=[x for x in rows if (x['case'],x['index'])==(row['case'],row['index'])
                and x['params']==[60,angle,tilt,depth,0]]
        item={k:prior[k] for k in ('case','index','params','visual_ok','motion_authorized')}
        assert not item['motion_authorized']
        if item['visual_ok']:
            assert bilateral(prior['visual'])
            try:
                for key,lift in [('entry',False),('exit','outward_exit')]:
                    item[key]=evaluate_arm(folder,assets,t,*obs,fine=True,transfer=True,
                        long_neck=f"entry{angle}",setback=depth/1000,lift=lift,
                        band_height=.060,neck_tilt=tilt)
            except Rejected as exc:
                item['rejection']=str(exc)
            item=json.loads(json.dumps(item,allow_nan=False))
            item['sides']=sides(item)
            item['failures']=stages(json.loads(json.dumps(item)))
        print(json.dumps(item,allow_nan=False),flush=True)
print("complete",flush=True)
