"""Compare both pear fixtures on the predeclared grid. CPU archive evidence only."""
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
raw = (here/'screen.log').read_bytes()
lines = raw.splitlines()
assert __debug__ and lines[-1] == b'complete' and len(lines) == 26
prior = (here.parent/'pearBand29.a45Os5qG/screen.log').read_bytes()
assert hashlib.sha256(prior).hexdigest() == '800162306427c6947df7ee4c310cbbf3d02cb8abdb069925d309f2a17a3ef186'
old = list(map(json.loads,prior.splitlines()[2:-1]))
meta, *rows = map(json.loads,lines[1:-1])
assert meta['grid'] == list(range(75,85))
assert meta['fixtures'] == [[i,i<2] for i in range(5)]
assert set(meta['sources']) == {'audit_can_arm.py','pear_band_screen.py','audit_pear_between.py'}
for name,digest in meta['sources'].items():
    assert hashlib.sha256((here/name).read_bytes()).hexdigest() == digest
assert rows[-3:] == old[-3:] and all(not r['precheck'] for r in rows[-3:])
assert not any(r['motion_authorized'] for r in [meta,*rows])
clear = {}
for r,(idx,h) in zip(rows[:-3],[(i,h) for i in (0,1) for h in meta['grid']],strict=True):
    assert (r['index'],r['height_mm']) == (idx,h)
    if h in (75,84):
        ref, = (a for a in old if a['index']==idx and a.get('height_mm')==h)
        assert r['geometry_only']==ref['geometry_only'] and r['visual_ok']==ref['visual_ok']
        for k,v in ref['sides'].items():
            assert abs(r['sides'][k]['arm_mm']-v['arm_mm']) < .01
    sides = r.get('sides',{})
    both = r['visual_ok'] and r['hull_ok'] and set(sides)=={'1.0','-1.0'} and all(v['clear'] for v in sides.values())
    assert both == r['geometry_only']
    if both:
        clear.setdefault(h,[]).append(idx)
    print(idx,h,both,[v['arm_mm'] for v in sides.values()])
print('both fixtures', [h for h in clear if clear[h]==[0,1]], 'offline only',hashlib.sha256(raw).hexdigest())
