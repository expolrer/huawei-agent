"""Offline 76 mm route review. No contact, closure or motion authorization."""
import hashlib
import json
from pathlib import Path

from audit_center_sweep import check_paths
from audit_long_group import verify_group
from audit_multi_pose import checked, sources
from pear_plan import slow76


def review(parent):
    job = parent / 'pear76SweepGroup29.FmLHap2M'
    sources(job, '1110c08efc2ea9be7d6af6b39b57d3000b37c5b98b2287e20f7064dc01c0c81c')
    if not __debug__ or (job/'batch.log').read_text().splitlines()[-1:] != ['observed 3 errors 0']:
        raise ValueError('unfinished 76 mm sweep')
    prior, summary = slow76(parent)
    if summary['sha256'] != 'eb98be4de7c25470a450ad90d1ba45f4b40446b9dbae1b628a4c907286aa0e50':
        raise ValueError('unexpected slow readback')
    vision = job/'vision'
    raw = (vision/'full_shelf_visual_readback.json').read_bytes()
    trial = verify_group(parent, vision, json.loads(raw), 0, 'PearCiderBottle', pear_sweep=True)
    active = trial['active_view']
    packet = json.loads((vision/'PearCiderBottle_tip/sweep.json').read_bytes())
    if (active['task_success'] or any(active[k] != v for k, v in packet.items())
            or any(packet[k] != prior[k] for k in ('entry_deg','tilt_deg','band_m','setback_m','additional_grid_um'))):
        raise ValueError('inconsistent 76 mm screen')
    clear = check_paths(packet, prior, summary, slow=True)
    if [(r['side'], r['steps']) for r in packet['sweeps']] != [(1, 1018), (-1, 1037)]:
        raise ValueError('changed 76 mm paths')
    return dict(clear=clear, sweeps=packet['sweeps'], calibration=summary,
                sha256=hashlib.sha256(raw).hexdigest(), motion_authorized=False)


def checked76(parent):
    audit=parent/'pear76Path29.47e2ad54e1a8'
    checked(audit/'audit_pear76_sweep.py','47e2ad54e1a81857aa28491e54ca5b0a7e990dea72d422ca5d587b4ca6f49e04')
    prior=json.loads((audit/'audit.log').read_bytes())
    if prior['clear']!=[1,-1] or prior!=review(parent):
        raise ValueError('76 mm sweep not independently cleared')
    return prior


if __name__ == '__main__':
    print(json.dumps(review(Path.cwd().parent), allow_nan=False))
