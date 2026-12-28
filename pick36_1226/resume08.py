"""Resume only the pinned combined08 development run. Recheck each saved trace first."""
import sys
import numpy as np
import combined08 as run

base = run.base
c = base.c


def compare(old, new, e, pinch):
    with np.load(old / 'motion.npz') as a, np.load(new / 'motion.npz') as b:
        for key in ('labels', 'offsets', 'goal', 'sku', 'seed', 'scale'):
            np.testing.assert_array_equal(a[key], b[key])
        change = np.nonzero(a['action'] != b['action'])
        if pinch is not None:
            close = np.flatnonzero(a['labels'] == 'close')
            first = int(close[0])
            assert first in (112, 113) and a['labels'][first-1] == 'settle'
            np.testing.assert_array_equal(close, np.arange(first, first+8))
            assert a['labels'][first+8] == 'grip' and a['sku'][e] == 33
            assert set(change[1]) == {e} and set(change[2]) == {7}
            np.testing.assert_array_equal(change[0], np.arange(first, len(a['labels'])))
            assert pinch == .033
            u = np.minimum(1., np.arange(1, len(a['labels'])-first+1)/8)
            for data, final in ((a, .040), (b, .041)):
                np.testing.assert_allclose(data['action'][first:,e,7],
                    .099+u*u*(3-2*u)*(final-.099), atol=1.e-14, rtol=0.)
            assert np.isclose(b['action'][-1, e, 7], .074 - pinch)
        else:
            assert not len(change[0])
        q0, q1 = a['start_stock'][e], b['start_stock'][e]
        assert np.isfinite(q1).all() and q0.shape == q1.shape == (108, 7)
        angles = np.degrees(np.arccos(np.clip(1 - 2*(q1[:, 3:5]**2).sum(1), -1, 1)))
        idx = 3 * int(b['sku'][e])
        pre = min(int(a['count'][e]), int(b['count'][e]), first if pinch is not None else 112)
        return dict(old=c.sha(old / 'results.json'), new=c.sha(new / 'results.json'),
                    max_stock_mm=float(1000*np.linalg.norm(q1[:, :3]-q0[:, :3], axis=1).max()),
                    target_mm=float(1000*np.linalg.norm(q1[idx, :3]-q0[idx, :3])),
                    max_tilt_deg=float(angles.max()), sku017_deg=float(angles[17]),
                    before_close=pre, state_diff=None if not pre else
                    np.max(abs(a['state'][:pre, e]-b['state'][:pre, e]), axis=0).tolist())


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in (['--check'], ['--run']):
        raise SystemExit('use --check or --run')
    assert c.sha(run.__file__) == '26df8cfd91226ba681ba145cfac9b034289e7c877da4564ee6ca24565794362c'
    assert c.sha('combined08.log') == 'b563cf77c7336763eb074224ce6fa5c72c52df78b61da53e099dfe7dbafe62b3'
    assert c.sha(run.out/'design.json') == 'a3574b6bd57193a7fccf550fee4ad632f9ba710037e6fb1c2257c519269ec721'
    assert run.preflight() == c.read(run.out/'design.json')
    # This interpreter alone uses the phase-aware command comparison.
    base.compare = compare
    if sys.argv[1] == '--check':
        for key, task in run.preflight()['tasks'].items():
            path = run.out/('regress'+key)
            if not path.exists():
                continue
            record = run.audit(path, task)
            if (path/'dev_only.json').exists():
                assert c.read(path/'dev_only.json') == record
            print(key, record['pair']['before_close'], sum(r['ok'] for r in record['rows']))
    else:
        print('RESUME_SHA', c.sha(__file__), flush=True)
        run.main()
