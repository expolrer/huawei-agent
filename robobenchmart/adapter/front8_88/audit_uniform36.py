"""Read-only audit of uniform36a; historical movies only serve as command references."""
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation


def references(root):
    original = root / 'episode-000-agl3qvy9/ep_000.npz'
    improved = root / 'liftD/00/movie.npz'
    for path, digest in [
        (original, '62713d093e0bbe029395e841931554f64291c7ecd5ade8bda4c58772ab61e070'),
        (improved, 'f020c8d756610ef9cfb83e1bd716da76ac1554db183af38e27ec6f7d7d9902b6'),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(path)
    with np.load(original) as old, np.load(improved) as new:
        raw, state, cmd = old['action'][:266], old['state'][:266], new['action']
    np.testing.assert_array_equal(raw[:209], cmd[:209])
    np.testing.assert_array_equal(raw[259:], cmd[259:])
    return raw, state, cmd


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None


def audit(folder, refs, case):
    raw, state, cmd = refs
    read = lambda path: json.loads(path.read_bytes())
    with np.load(folder/'relative.npz') as trace, np.load(folder/'movie.npz') as movie:
        frames, q, links = trace['frame'], trace['q'], trace['links']
        n = len(frames)
        if not 0 < n <= 266 or links.shape != (n, 8, 4, 4) or not (
                np.isfinite(q).all() and np.isfinite(links).all()):
            raise ValueError('invalid trajectory')
        eq = np.testing.assert_array_equal
        eq(frames, np.arange(n))
        eq(trace['reference'], raw)
        eq(trace['command'], cmd)
        eq(movie['action'], cmd[:n])
        eq(movie['state'][:, :7], q[:, 4:11])
        eq(trace['attached'], frames >= 209)
        near = lambda a, b: np.testing.assert_allclose(a, b, atol=1e-5, rtol=0)
        near(q[0, 4:11], state[0, :7])
        near(q[0, 11:13], state[0, 7])
        errors = np.rad2deg(abs(q[:, 4:11] - state[:n, :7])).max(axis=1)
        held, clear = movie['held'], movie['clearance']
        result = dict(case=case, attempted=n, completed=len(held),
                      first_edit=first((raw[:n] != cmd[:n]).any(axis=1)),
                      first_arm_over_half_deg=first(errors > .5),
                      first_bind=first(trace['attached']), first_hold=first(held),
                      perturbation=trace['perturbation'].tolist(), handoff=False)
        for i in (0, 86):
            if i >= n:
                continue
            pose = read(folder/f'pose{i}.json')
            ref = read(folder.parent/'00'/f'pose{i}.json')
            eq(pose['case'], case)
            eq(pose['names'], ref['names'])
            eq(pose['origin'], trace['origin'])
            eq(pose['error'], trace['perturbation'])
            eq(pose['actual'], q[i, 4:13])
            eq(pose['links'], links[i])
            delta = np.linalg.solve(np.asarray(ref['links']), links[i])
            mm = np.linalg.norm(delta[:, :3, 3], axis=1)*1000
            deg = Rotation.from_matrix(delta[:, :3, :3]).magnitude()*180/np.pi
            if mm.max() > 1 or deg.max() > .5 or errors[i] > .5:
                raise ValueError(('alignment', i))
            result[str(i)] = dict(mm=mm.tolist(), deg=deg.tolist(), arm_deg=float(errors[i]),
                                  archive=pose['archive'], world=pose['base_world'], lift=pose['lift'])
        if (folder/'pass.json').is_file():
            info = read(folder/'pass.json')
            eq(info, read(folder/'measured.json'))
            eq(info['case'], case)
            eq(info['actor'], pose['actor'])
            if not (n == len(held) == len(clear) == 266 and held[203:].all()
                    and errors[265] <= .5 and info['offset'] <= .1
                    and max(info['base'], info['lift']) <= .001
                    and clear[-1] == info['clearance'] and clear[-1] > 0):
                raise ValueError('incomplete handoff')
            result['handoff'] = True
        return result


if __name__ == '__main__':
    root = Path.cwd()
    refs = references(root)
    for i, row in enumerate(json.loads((root/'aligned_stations.json').read_bytes())['poses']):
        folder = root/'uniform36a'/f'{i:02d}'
        print(json.dumps(audit(folder, refs, row['case']), allow_nan=False))
