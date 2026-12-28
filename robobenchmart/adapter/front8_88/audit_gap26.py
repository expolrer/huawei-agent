"""Read-only reconstruction of finger proximity and rear contact on orange_gap26."""
import json
from pathlib import Path
import math


def inspect(path):
    front = 'scene-0_' + json.loads((path.parent/'station.json').read_bytes())['job']['actor']
    rear = front[:-1] + '1'
    first = {}
    for i, tick in enumerate(map(json.loads, path.read_text().splitlines())):
        assert tick['frame'] == i//5 and len(tick['pairs']) == len(tick['gap'])
        if i < 429:
            continue
        for (a, b, impulse), gap in zip(tick['pairs'], tick['gap']):
            if front not in (a,b) or not gap['points']:
                continue
            other = b if a == front else a
            mm = min(pt[0] for pt in gap['points'])*1000
            assert math.isfinite(mm) and impulse == max(pt[1] for pt in gap['points'])
            if other == rear:
                if i == 429:
                    first['start_mm'] = min(first.get('start_mm', math.inf), mm)
                if not all(gap['sleep']):
                    first.setdefault('awake', i)
                if impulse > 5e-4:
                    first.setdefault('rear', [i, mm, impulse])
            elif other.endswith('finger_link'):
                first.setdefault('finger_pair', [i, mm])
                if impulse > 5e-4:
                    first.setdefault('finger_load', [i, mm, impulse])
    return first


for path in sorted(Path('orange_gap26').glob('*/lift8/*/substeps.jsonl')):
    print(path.parts[1], path.parent.name, inspect(path))
