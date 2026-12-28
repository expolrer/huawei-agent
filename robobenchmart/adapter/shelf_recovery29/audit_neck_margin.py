"""Offline: score the same 48 frozen cases with the two opposite mount drifts."""
from collections import Counter
import hashlib
import json
from pathlib import Path


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def bilateral(paths):
    return sorted(p[0] for p in paths) == [-1, 1] and all(
        len(p) == 4 and p[1:3] == [24, 0] and
        sorted(v['offset_mm'] for v in p[3]) == [-1, 0, 1] and
        all(v['status'] == 'bilateral' for v in p[3]) for p in paths)


def decode(folder, cross, pitch, *, quiet=False, span=False, middle=False, recess=False, high_front=False, front_seat=False, mid_band=False, deep_angle=False):
    assert not deep_angle or (middle and not (high_front or recess or front_seat or mid_band))
    assert not mid_band or (middle and not (high_front or recess or front_seat))
    assert not front_seat or (middle and not high_front and not recess)
    assert not high_front or (middle and not recess)
    assert not recess or middle
    assert not middle or span
    assert not (span and pitch)
    log = folder/'screen.log'
    lines = log.read_bytes().splitlines()
    assert len(lines) == 79 and lines[-1] == b'complete', 'incomplete screen'
    first, meta, *records = map(json.loads, lines[:-1])
    json.dumps(records, allow_nan=False)
    assert first['source'] == '18ddfe474f9e2d8f0cc58d889f1611d0a04e4aa18d024a98dbf172fb280b581f'
    driver, evaluator = (
        ('394efa1818ce05a5c7d867acb1a0f13f9878b5d2f874dbf18f3e29d4c881ada2',
         '045f46a2fb62e5f5930559295712abb4aadb841fe6124592bdb3dfd33b8e7fe3') if pitch else
        ('ac345801bafd3b285974dcaf542df46c9f480d14b2081558fc5585b9125e6cbf',
         '25cd188e89c22efef8ad2140f2878e51685913a5b375dfa35abccf5b43adcf15'))
    if span:
        driver = '505aefc0bbddde9b1f2868e85a5a89c5dc1585754bbc9202c7cd09129e631db7'
        evaluator = '33f62c9100521b9690d9fc6da5f8c9d424026a876ffa4fed36459cc17fec3d65'
    if middle:
        driver = '89b280bddfeddaf9a87ce8875f8c8d604a865007a390e3eb2eb448614d46d126'
        evaluator = 'f1bbdc37f1ee37b10de8f2398bd7a451f8cb6210c1ce5024bc9a48da1c45ff29'
    if recess:
        driver = '1db9ae45bf8edc98d77c72282ce19a97a55036673dda24432835257ca57ba0c6'
        evaluator = 'b1b00eae6079469ca3be4495af2853e5beb76b2883fa3805d8de6a2c11bc09a7'
    if high_front:
        driver = '478f3429b0156f1fdd046cf04d21182e29c67502fa78ebb4f95d6c917c8c98d6'
        evaluator = 'f5ed70880a076b4f1ec7a931a966d122126b324d75079ad92b7c514e58c4ced6'
    arm = '86c079994db133dafb2ffdb9d1dd2fe43fd80784be2c055bb507d7d214f3a611'
    if front_seat:
        driver = 'c0750113afc9dc3969e562b0da21726a29407ca2187c6ef71ed0999a4b05f504'
        evaluator = '20eb15d296ccca139c51e566b45769fd5236d55f6968a409f833b2bb8a38ac53'
        arm = '1c517e200bc516fc40f5aff8e39dee2da138baeb227bba12011621ad39f4b27b'
    if mid_band:
        driver = '555f3105e1ed8f5e84d654d6d525144ab4abf18a82016451c28662b403a0953b'
        evaluator = '22d97e26a556499237110399ab5a7a97b2d994b8f00939cde1a44ba21ab8bfbb'
        arm = '1c517e200bc516fc40f5aff8e39dee2da138baeb227bba12011621ad39f4b27b'
    if deep_angle:
        driver = 'c1821a946cc467c726ca76cdf2e99e27c0d272b22a1329ec8819630bd8aa5934'
        evaluator = '3ff8af35caa928b30a75e831b8479669204ebe8b47d5644b3d1b4d70fff174ec'
        arm = '1c517e200bc516fc40f5aff8e39dee2da138baeb227bba12011621ad39f4b27b'
    assert meta.get('deep_angle', False) is deep_angle
    assert meta.get('mid_band', False) is mid_band
    assert meta.get('front_seat', False) is front_seat
    assert meta.get('high_front', False) is high_front
    assert meta.get('recess', False) is recess
    assert meta.get('middle', False) is middle
    assert meta.get('span', False) is span
    assert digest(folder/'neck_margin_pair.py') == meta['code'] == driver
    assert digest(folder/'neck_margin.py') == meta['evaluator'] == evaluator
    assert digest(folder/'neck_access_arm.py') == arm
    assert meta['cross'] is cross and meta.get('pitched', False) is pitch and meta['registered']
    assert not any(r.get('motion_authorized', False) for r in [first, meta, *records])
    assert not any(meta[k] for k in ('inset', 'trim', 'fallback'))
    assert meta['yaw_deg'] == meta['depth_offsets_mm'] == [-.5, .5]
    skipped = [r for r in records if r.get('precheck') is False]
    assert len(skipped) == 4 and [r['fixture'] for r in skipped] == [e[:2] for e in meta['schedule'] if not e[2]]
    rows = {}
    it = iter(records[4:])
    for drift in (1, -1):
        for case, idx, ok in meta['schedule']:
            if not ok:
                continue
            start, calibration = next(it), next(it)
            assert start['fixture'] == calibration['fixture'] == [case, idx] and calibration['calibration']
            assert start['injected_mm'] == dict(head=drift, wrist=-drift, right_head=drift)
            assert start['mount_mm'] == (-drift if cross else drift)
            for delta in (-.5, .5):
                for yaw in (-.5, .5):
                    r = next(it)
                    assert (r['case'], r['index'], r['delta_mm'], r['yaw_deg']) == (case, idx, delta, yaw)
                    deep = r['depth_mm'] < -3
                    plan = ([60, 56.5, -6, 22.5, 0] if deep else [54, 59, -2, 24.5, 0]) if pitch else [60 if deep else 51, 59, -2, 24.5, 0]
                    if span:
                        plan = [60,56.5,-4,22.5,0] if deep else [57,59,-2,24.5,0]
                    if middle and deep and r['depth_mm'] >= -6.5:
                        plan = [60,59,-2,24.5,0]
                    if recess and r['depth_mm'] < -6.5:
                        plan = [60,56.5,-4,23.5,0]
                    if high_front and not deep:
                        plan = [60,59,-2,24.5,0]
                    if front_seat and not deep:
                        plan = [57,59,-2,24,0]
                    if mid_band and -6.5 <= r['depth_mm'] < -3:
                        plan = [57,59,-2,24.5,0]
                    if deep_angle and r['depth_mm'] < -6.5:
                        plan = [60,56,-4,22.5,0]
                    assert r['params'] == plan
                    assert bilateral(r.get('visual', [])) == r['visual_ok'] == r['visual_choice']
                    passed = False
                    if r['visual_ok']:
                        assert bilateral(r['hull']) == r['hull_ok']
                        passed = r['hull_ok'] and set(r['sides']) == {'1.0', '-1.0'} and all(s['clear'] for s in r['sides'].values())
                    assert r['geometry_only'] == passed
                    rows[case[0]+str(idx), drift, delta, yaw] = r
    assert len(rows) == 48 and next(it, None) is None
    if quiet:
        return rows, skipped
    print(folder, digest(log)[:12], 'visual / geometry', sum(r['visual_ok'] for r in rows.values()),
          sum(r['geometry_only'] for r in rows.values()))
    for field in ('visual', 'hull'):
        failures = Counter((sign, v['offset_mm'], v['status']) for r in rows.values()
                           for sign, _, _, pads in r.get(field, []) for v in pads if v['status'] != 'bilateral')
        print(field, failures)
    return rows, skipped


def review(base, pitch=False, span=False, middle=False, recess=False, high_front=False, front_seat=False, mid_band=False, deep_angle=False):
    version = 'Pitch29.045f46a2fb62' if pitch else 'Margin29.25cd188e89c2'
    if span:
        version = 'Span29.33f62c910052'
    if middle:
        version = 'Middle29.f1bbdc37f1ee'
    if recess:
        version = 'Recess29.b1b00eae6079'
    if high_front:
        version = 'HighFront29.f5ed70880a07'
    if front_seat:
        version = 'FrontSeat29.20eb15d296cc'
    if mid_band:
        version = 'MidBand29.22d97e26a556'
    if deep_angle:
        version = 'DeepAngle29.3ff8af35caa9'
    flags=dict(span=span, middle=middle, recess=recess, high_front=high_front, front_seat=front_seat, mid_band=mid_band, deep_angle=deep_angle)
    a, sa = decode(base/('neck'+version), False, pitch, **flags)
    b, sb = decode(base/('neckCross'+version), True, pitch, **flags)
    if deep_angle or recess or high_front or front_seat or mid_band:
        for new, prefix, cross in [(a, 'neck', False), (b, 'neckCross', True)]:
            old, skipped = decode(base/(prefix+'Middle29.f1bbdc37f1ee'), cross, False,
                                  quiet=True, span=True, middle=True)
            assert skipped==sa and old.keys()==new.keys()
            for k,r in old.items():
                assert abs(new[k]['depth_mm']-r['depth_mm']) < 1.e-6
                expected=r['params'].copy()
                if recess and round(r['depth_mm'],12) < -6.5:
                    expected[3] += 1.
                if high_front and round(r['depth_mm'],12) >= -3:
                    expected[0] += 3
                if front_seat and round(r['depth_mm'],12) >= -3:
                    expected[3] -= .5
                if mid_band and -6.5 <= round(r['depth_mm'],12) < -3:
                    expected[0] -= 3
                if deep_angle and round(r['depth_mm'],12) < -6.5:
                    expected[1] -= .5
                assert new[k]['params']==expected
            if high_front or front_seat or mid_band or deep_angle:
                assert sum(r['params']!=new[k]['params'] for k,r in old.items())==16
            print(prefix, 'changed plans', sum(r['params']!=new[k]['params'] for k,r in old.items()),
                  'old/new geometry', Counter((r['geometry_only'],new[k]['geometry_only']) for k,r in old.items()))
    elif middle:
        for new, prefix, cross in [(a, 'neck', False), (b, 'neckCross', True)]:
            old, skipped = decode(base/(prefix+'Span29.33f62c910052'), cross, False,
                                  quiet=True, span=True)
            assert skipped == sa and old.keys()==new.keys()
            for k,r in old.items():
                assert abs(new[k]['depth_mm']-r['depth_mm']) < 1.e-6
                if not -6.5 <= r['depth_mm'] < -3:
                    assert new[k]['params']==r['params']
            print(prefix, 'changed plans', sum(r['params']!=new[k]['params'] for k,r in old.items()))
    assert a.keys() == b.keys() and sa == sb
    for item in sorted(set(k[0] for k in a)):
        keys = [k for k in a if k[0] == item]
        assert len(keys) == 8
        print(item, 'each / both', *(sum(all(d[k]['geometry_only'] for d in sets) for k in keys)
                                     for sets in ((a,), (b,), (a, b))))
    print('both drifts', sum(a[k]['geometry_only'] and b[k]['geometry_only'] for k in a), '/48; offline only')


if __name__ == '__main__':
    import sys
    assert __debug__ and sys.argv[1:] in ([], ['--pitch'], ['--span'], ['--middle'], ['--recess'], ['--high-front'], ['--front-seat'], ['--mid-band'], ['--deep-angle'])
    recess='--recess' in sys.argv
    high_front='--high-front' in sys.argv
    front_seat='--front-seat' in sys.argv
    mid_band='--mid-band' in sys.argv
    deep_angle='--deep-angle' in sys.argv
    middle=recess or high_front or front_seat or mid_band or deep_angle or '--middle' in sys.argv
    review(Path.cwd(), pitch='--pitch' in sys.argv, span=middle or '--span' in sys.argv,
           middle=middle, recess=recess, high_front=high_front, front_seat=front_seat, mid_band=mid_band, deep_angle=deep_angle)
