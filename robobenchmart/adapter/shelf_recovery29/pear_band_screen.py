"""Offline comparison of axial grasp bands. Never issue arm commands."""
import hashlib
import json
import os
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
base = here.parent
assert __debug__ and Path.cwd() == base and os.environ['CUDA_VISIBLE_DEVICES'] == ''
sys.path.insert(1, str(base/'sakeFacet29.UUn2MsWv'))
sys.path.insert(2, str(base/'longSplitPlan29.tvwEx5OA'))
from audit_can_arm import evaluate_arm
import sake_facet as f
from audit_long_bands import sides


def emit(**row):
    print(json.dumps(dict(row, motion_authorized=False), allow_nan=False), flush=True)


def sweep(folder, assets, trial, obs, index, grid):
    pending = []
    for h in grid:
        row = dict(index=index, height_mm=h, visual_ok=False, geometry_only=False)
        try:
            paths, ends, radius = f.plan(folder, trial, obs, [h,56.25,-6,23,0])
            row.update(visual=paths, visual_ok=f.bilateral(paths))
        except f.Rejected as exc:
            row['rejection'] = str(exc)
            ends, radius = [], None
        pending.append((row, ends, radius))
    # Freeze all visual hypotheses before scoring either direction on archived meshes.
    packet = f.checked(folder/'posthoc_geometry.json', archives[index])
    archive = json.loads(packet)
    assert len(archive['poses']) == 108 and archive['target'] == trial['neighbor_audit']['target']
    for row, ends, radius in pending:
        if row['visual_ok']:
            assert len(ends) == 2
            row['hull'] = [[path[0],24,0,f.closure_screen(archive,m[:3,3],m[:3,:3],radius,dense=True)]
                           for path,m in zip(row['visual'],ends,strict=True)]
            row['hull_ok'] = f.bilateral(row['hull'])
            try:
                for stage,lift in [('entry',False),('exit','outward_exit')]:
                    row[stage] = evaluate_arm(folder,assets,trial,*obs,fine=True,transfer=True,
                                              long_neck='entry56.25',setback=.023,lift=lift,
                                              band_height=row['height_mm']/1000,neck_tilt=-6)
            except f.Rejected as exc:
                row['rejection'] = str(exc)
            row = json.loads(json.dumps(row,allow_nan=False))
            row['sides'] = sides(row)
            row['geometry_only'] = (row['hull_ok'] and len(row['sides'])==2 and
                                    all(v['clear'] for v in row['sides'].values()))
        emit(**row)


archives = ['bc4378bd4282b460cb11ba3948ad17d033bf83679101ff0945dd6bfa570d5fba',
            '8958865414280e92c0b4a4d4ea80a82bb437aeeefff2cc41a6656b4d522d45ec']
assert sys.argv[1:] in (['--check'], ['--offline'], ['--between'])
f.sources(f.src,'699e5b7b83852ecdb57a52f3aeda19e550318e1a57fee63813096142c6e890f4')
f.checked(Path(f.__file__),'f72303bbc93ebbd64806b9ac00fb223f5dc55c95818538029979ee773468ef0e')
assert Path(evaluate_arm.__code__.co_filename).resolve().parent == here
rows = [r for r in f.schedule(base) if r['case']=='PearCiderBottle']
assert sorted(r['index'] for r in rows)==list(range(5))
assert sorted(r['index'] for r in rows if r['eligible'])==[0,1]
grid = [75,84,90,60]
if sys.argv[1:] == ['--between']:
    # Freeze the whole interval between the original clear and obstructed bands.
    ref = f.checked(base/'pearBand29.a45Os5qG/screen.log',
                    '800162306427c6947df7ee4c310cbbf3d02cb8abdb069925d309f2a17a3ef186')
    assert ref.splitlines()[-1] == b'complete'
    grid = list(range(75,85))
emit(grid=grid, fixtures=[(r['index'],r['eligible']) for r in rows],
     sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in here.glob('*.py')})
if sys.argv[1:] != ['--check']:
    for r in sorted(rows,key=lambda r:r['index']):
        if r['eligible']:
            sweep(*f.inputs(base,r),r['index'],grid)
        else:
            emit(index=r['index'],precheck=False,contact=r.get('contact'),below=r.get('below'))
    print('complete',flush=True)
