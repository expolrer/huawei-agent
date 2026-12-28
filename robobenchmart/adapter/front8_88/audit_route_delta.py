"""Matched development pairs only. No holdout inputs."""
from collections import Counter
from pathlib import Path
from audit_pair_stations import inspect, stages


def compare_routes(root, new='fixed_route01'):
    assert new in ('fixed_route01','fixed_route02')
    old = 'fixed_base01'
    baseline = {(r['id'], r['scale']): r for r in inspect(root, old)}
    if len(baseline) != 360:
        raise ValueError('incomplete baseline')
    fields = ['seed', 'sku', 'level', 'column', 'station_sha', 'prep_over_limit',
              'object_dx_mm', 'object_dy_mm', 'idle_jaw_minus_archive_mm', 'approach_jaw_minus_demo_mm']
    for tag in ('idle', 'approach'):
        fields.extend(f'{tag}_J{i}_rad' for i in range(1, 8))
    for frame in (0, 86):
        fields.extend(f'frame{frame}_{k}' for k in ('x_mm', 'y_mm', 'lift_mm', 'yaw_deg'))
    counts, changes = {}, []
    seen = set()
    for row in inspect(root, new):
        key = row['id'], row['scale']
        prev = baseline[key]
        different = [k for k in fields if prev[k] != row[k]]
        if key in seen or different:
            raise ValueError((key, different))
        seen.add(key)
        a, = stages(root, [prev], old)
        b, = stages(root, [row], new)
        totals = counts.setdefault((row['sku'], row['scale']), Counter())
        totals.update({k: v for k, v in b.items() if k not in ('sku', 'scale')})
        delta = tuple(b[k]-a[k] for k in ('held6', 'exit6', 'handoff'))
        if any(delta):
            changes.append((key, row['sku'], delta))
    if {i for i,s in seen if s==1} != {i for i,s in seen if s==2}:
        raise ValueError('unpaired scales')
    return counts, changes


if __name__ == '__main__':
    import sys
    counts, changes = compare_routes(Path.cwd(), *sys.argv[1:])
    for scale in (1, 2):
        print(scale, sum((c for (_, s), c in counts.items() if s==scale), Counter()))
    print(changes)
