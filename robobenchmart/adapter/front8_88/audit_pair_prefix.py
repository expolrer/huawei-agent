"""Compare saved same-seed development rollouts before controller takeover."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read(folder, name):
    return json.loads((folder / (name + '.json')).read_bytes())


def audit(root, batch='dev_pair01', modes=('expert', 'policy'), ids=range(40,400,50)):
    data = root / 'front400_v2'
    src = root / 'episode-000-agl3qvy9/ep_000.npz'
    assert hashlib.sha256(src.read_bytes()).hexdigest() == '62713d093e0bbe029395e841931554f64291c7ecd5ade8bda4c58772ab61e070'
    with np.load(src) as ref:
        commands = ref['action'][:86]
        q86 = ref['state'][86, :7]
    jobs = list(csv.DictReader((data / 'planned.csv').open()))
    poses = read(root, 'aligned_stations')['poses']
    for i in ids:
        job = jobs[i]
        assert job['split'] == 'val'
        profile = poses[12 * (int(job['level']) - 2) + int(job['column']) - 1]['profile']
        rng = np.random.default_rng(int(job['seed']))
        rng.uniform(-1, 1, 2)
        bias = np.random.default_rng(881000).uniform(-1, 1, 4) * [.015, .012, np.deg2rad(1), .008]
        error = bias + rng.uniform(-1, 1, 4) * [.001, .001, np.deg2rad(.05), .001]
        snapshots = []
        for mode in modes:
            folder = data / batch / mode / f'{i:03}'
            station = read(folder, 'station')
            start = read(folder, 'start')
            assert station['job']['id'] == i and station['job']['seed'] == int(job['seed'])
            assert station['job']['actor'] == start['actor'] == job['actor']
            assert station['lock']['trace_sha256'] == profile['trace_sha256']
            lock = station['lock']
            assert lock['arm_reference_rad'] == profile['measured_arm_rad']
            if batch == 'dev_retrained01':
                assert station == read(data/'accepted'/f'{i:03}', 'station')
                log = (data/batch/f'{mode}-{i}.log').read_text()
                line, = [s for s in log.splitlines() if s.startswith('foot correction [')]
                delta = np.asarray([float(v) for v in line.partition('[')[2].rstrip(']').split()])
                assert delta.shape == (3,) and abs(delta).max() < .03
                assert abs(lock['lift_reference_m'] - profile['lift_m'] - error[3] - delta[2]) < 1e-8
            errors = lock['max_readback_errors']
            assert 0 <= errors['joint_max_abs'] <= 1e-5
            assert 0 <= errors['base_translation_m'] <= 1e-5
            assert 0 <= errors['base_rotation_deg'] <= .002
            np.testing.assert_allclose(station['errors'], error, atol=1e-12, rtol=0)
            with np.load(folder / 'initial.npz') as initial, np.load(folder / 'movie.npz') as movie:
                state, action = movie['state'], movie['action']
                assert len(state) > 86 and state.shape == action.shape
                np.testing.assert_array_equal(action[:86], commands)
                np.testing.assert_array_equal(initial['state'], state[0])
                np.testing.assert_allclose(state[86, :7], start['start_q'], atol=1e-6, rtol=0)
                frames = {k: initial[k] for k in initial.files if any(s in k for s in ('depth','mask','valid','cam2world','intrinsic'))}
                for key in ('head_rgb', 'wrist_rgb'):
                    frames[key] = movie[key][:87]
                signals = np.column_stack((movie['held'], movie['clearance']))
                assert len(signals) == len(state) and np.isfinite(signals).all()
                assert np.isfinite(state).all() and np.isfinite(action).all()
                snapshots.append((state, action, frames, start, signals))
        (a, u, f, x, p), (b, v, g, y, q) = snapshots
        assert f.keys() == g.keys()
        diff = np.flatnonzero(np.any(u[:min(len(u),len(v))] != v[:min(len(u),len(v))], axis=1))
        common = int(diff[0]) if diff.size else min(len(u),len(v))
        yield dict(id=i, sku=job['sku'], first_command_diff=int(diff[0]) if diff.size else None,
                   common_commands=common, action_lengths=[len(u),len(v)],
                   common_state_max=float(abs(a[:common]-b[:common]).max()),
                   common_held_diff=int(np.count_nonzero(p[:common,0]!=q[:common,0])),
                   common_clearance_mm=float(abs(p[:common,1]-q[:common,1]).max()*1000),
                   idle_deg=float(np.rad2deg(abs(a[0,:7]-profile['measured_arm_rad']).max())),
                   approach_deg=float(np.rad2deg(abs(a[86,:7]-q86).max())),
                   pair_state_max=float(abs(a[:87]-b[:87]).max()),
                   pair_foot_mm=float(np.linalg.norm(np.subtract(x['foot'],y['foot']))*1000),
                   pair_mount_max=float(abs(np.subtract(x['mount'],y['mount'])).max()),
                   changed_values={k:int(np.count_nonzero(f[k]!=g[k])) for k in f if not np.array_equal(f[k],g[k])})


if __name__ == '__main__':
    for result in audit(Path.cwd()):
        print(json.dumps(result, allow_nan=False))
