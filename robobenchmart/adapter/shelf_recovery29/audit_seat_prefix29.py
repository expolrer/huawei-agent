"""Posthoc comparison of the three preset bottle returns; no motion interface."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from inspect_rest_hover import trace_delta
from review_free_stand import review

PAIRS = {
    'SakeBottle': ('sakeRingPreview29.EAhTkqkh', 'sakeRingSeat29.euwlqGVa', 9, 760,
                   '12fc84ae00610b4a161f6ae8e7a182cc068f32ce4be4a8339f9c8f8af01cb975'),
    'PearCiderBottle': ('pearRingPreview29.JTP4904H', 'pearRingSeat29.4dcecEf3', 6, 754,
                        'a73a2f6bf4a6edfd39bfde1dcad08eb2b27a5f26aff75f2cc927f9d638fce93a'),
    'AmberLagerBottle': ('amberSeatPreview29.Mmp1BD1O', 'amberSeat29.dSgxIs10', 3, 742,
                         '58f9d0f9c948565aeeca279dc6e57356e04749f38d331313b1f58dd979edab2b'),
}


def compare(root, sku):
    old, new, col, n, digest = PAIRS[sku]
    a, b = [root/job/'vision' for job in (old, new)]
    packet = 'full_shelf_visual_readback.json'
    raw = (a/packet).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('reference changed')
    prior, = json.loads(raw)['trials']
    if prior['case'] != sku or prior['slot'] != [4,col,1] or len(prior['active_view']['return_trace']) != n:
        raise ValueError('wrong reference')
    result = dict(sku=sku, source='centered_rest_fixture', completed=False,
                  frames=0, arrays=0, missing=[], changed=[])
    for f in sorted((a/(sku+'_tip')).glob('*.npz')):
        if f.name == 'pad_audit.npz':
            continue  # includes the entire run, not just the paired prefix
        g = b/f.parent.name/f.name
        if not g.is_file():
            result['missing'].append(g.name)
            continue
        with ZipFile(f) as x, ZipFile(g) as y:
            if sorted(x.namelist()) != sorted(y.namelist()) or any(x.read(k) != y.read(k) for k in x.namelist()):
                result['changed'].append(f.name)
                continue
            result['frames'] += 1
            result['arrays'] += len(x.namelist())
    if not (b/packet).is_file():
        return result
    data = (b/packet).read_bytes()
    trial, = json.loads(data)['trials']
    if any(trial[k] != prior[k] for k in ('case','slot','station','disturbance_source','shelf_from_world')):
        raise ValueError('station or source changed')
    if trial['disturbance_source'] != result['source']:
        raise ValueError('unexpected disturbance')
    view = trial['active_view']
    result.update(completed=True, sha256=hashlib.sha256(data).hexdigest(), status=view['status'],
                  reason=view.get('reason'), cap=view.get('load_cap_n'))
    trace = view.get('return_trace', [])
    result['steps'] = len(trace)
    if len(trace) == n:
        result['delta'] = trace_delta(prior['active_view']['return_trace'], trace)
    if 'release_evidence' in view:
        result['release'] = review(b.parent,sku)
    return result


if __name__ == '__main__':
    for sku in PAIRS:
        print(json.dumps(compare(Path.cwd(),sku), allow_nan=False))
