"""Audit the 150 fixed seeds and publish a verified assembly without editing old stores."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import zarr

ROOT = Path.home() / 'robot/robobenchmart-dexgraspvla'
DATA = ROOT / 'data/unified_transport_v2'
V17 = DATA / 'unified_v17'
ASSEMBLER = ROOT / 'versions/unified_transport_v2/adaptive_safe_v17/assemble_unified_training.py'
ARRAYS = ('head_rgbm', 'wrist_rgb', 'robot_state', 'action')
PHASES = ['grasp_prefix', 'withdraw', 'carry', 'open', 'settle']
MIN_FREE = 8 * 1024**3


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('x') as stream:
        json.dump(value, stream, indent=2)
    tmp.rename(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def key(entry):
    return entry['item'], int(entry['seed'])


def audit_case(row, original):
    case = Path(row['case']).resolve()
    require(case.is_relative_to(DATA.resolve()), f'Case outside collection area: {case}')
    entry, attempt, replay = (load(case / n) for n in ('entry.json', 'attempt.json', 'replay.json'))
    require(key(row) == key(entry) == key(attempt) == key(original), f'Wrong seed: {case}')
    require(entry['source_npz'] == attempt['source_npz'] == original['source_npz'],
            f'Wrong source recording: {case}')
    require(attempt['success'] is True and replay['verified'] is True and replay['environment_success'] is True,
            f'Independent replay gate not met: {case}')
    require(replay['seed'] == row['seed'] and replay['minimum_visible_mask_iou'] >= .95
            and replay['head_rgb_max_mean_error'] <= 5 and replay['wrist_rgb_max_mean_error'] <= 5
            and replay['state_max_abs_error'] <= .01 and replay['max_body_drift'] <= .03
            and replay['max_base_translation_m'] <= .02, f'Replay metrics outside gate: {case}')
    stable = replay['release_stability']
    require(stable['passed'] is True and stable['stable_window_steps'] == 20
            and stable['all_target_centers_in_goal'] is True and stable['released_entire_window'] is True
            and stable['max_motion_m'] <= .01, f'No stable release: {case}')
    expected_actor = original.get('target_actor')
    if expected_actor:
        require(attempt['target_actor'] == expected_actor, f'Target changed: {case}')
    path = case / 'recording.npz'
    with np.load(path, allow_pickle=False) as d, np.load(original['source_npz'], allow_pickle=False) as src:
        n = len(d['action'])
        require(int(d['seed']) == row['seed'] and n == replay['frames'] == attempt['frames'],
                f'Recording identity or frame count changed: {case}')
        require(str(d['target_actor']) == attempt['target_actor'], f'Recording actor changed: {case}')
        require(all(len(d[k]) == n for k in (*ARRAYS, 'full_actions', 'phase')), f'Unaligned data: {case}')
        action, full, phase = d['action'], d['full_actions'], d['phase']
        require(np.array_equal(action, full[:, :8]) and np.isfinite(full).all()
                and np.isfinite(d['robot_state']).all(), f'Invalid stored commands: {case}')
        transitions = np.r_[0, 1 + np.flatnonzero(phase[:-1] != phase[1:]), n]
        require(list(phase[transitions[:-1]]) == PHASES and list(np.diff(transitions)[2:]) == [192, 12, 60],
                f'Unified phase order/durations changed: {case}')
        cut = int(transitions[1])
        require(cut == attempt['source_grasp_prefix_steps']
                and np.array_equal(d['setup_actions'], src['setup_actions']),
                f'Grasp boundary or original setup changed: {case}')
        recollect = attempt.get('grasp_recollected')
        if recollect is None:
            require(0 < cut <= original['grasp_prefix_end']
                    and np.array_equal(full[:cut], src['full_actions'][:cut]),
                    f'Original grasp commands changed: {case}')
        else:
            prefix = recollect['original_verified_prefix_steps']
            proof = attempt['verified_grasp_prefix']
            witness = replay['regrasp_replay']
            recentered = recollect.get('reference_recentered') is True
            if recentered:
                source_events = load(V17/'train/slam_210012/physical_events.json')
                recorded_shift = (np.asarray(source_events[prefix-1]['object_xyz'])
                                  - np.asarray(source_events[original['close_start']-1]['object_xyz']))
                correction = np.asarray(recollect['original_push_correction_m'])
                require(correction.shape == (3,) and .008 < np.linalg.norm(correction) < .04
                        and np.linalg.norm(correction-recorded_shift) <= .001,
                        f'Regrasp correction does not match original displacement: {case}')
            require(key(row) == ('slam', 210012)
                    and recollect['original_close_start'] == original['close_start']
                    and recollect['original_grasp_prefix_steps'] == original['grasp_prefix_end']
                    and prefix == original['close_start'] - (36 if recentered else 8) and 0 < prefix < cut
                    and proof['frames'] == prefix and proof['minimum_mask_iou'] >= .95
                    and proof['maximum_head_rgb_error'] <= 5 and proof['maximum_wrist_rgb_error'] <= 5
                    and attempt['prefix_state_max_error'] <= .01
                    and np.array_equal(full[:prefix], src['full_actions'][:prefix]),
                    f'Recollected grasp does not preserve verified original approach: {case}')
            require(all(np.array_equal(d[k], src[k]) for k in ('env_id','scene_dir','instance_id','target_actor'))
                    and recollect['target_actor'] == expected_actor
                    and recollect['max_neighbor_shift_m'] <= .001
                    and witness['held_before_withdrawal'] is True
                    and witness['max_neighbor_shift_m'] <= .001,
                    f'Recollected grasp target or independent replay witness differs: {case}')
    return dict(item=row['item'], seed=row['seed'], case=str(case), frames=n,
                phase_starts=transitions[:-1].tolist(), sha256=digest(path))


def ready_evidence(collection):
    master_path = ROOT / 'data/multi5_training_manifest.json'
    master = load(master_path)
    expected = {(d['item'], s) for d in master['datasets'] for s in d['train_seeds']}
    val = {(d['item'], s) for d in master['datasets'] for s in d['validation_seeds']}
    require(len(expected) == 150 and len(val) == 250 and not (expected & val), 'Original split changed')
    original = {key(e): e for e in load(DATA / 'original_training_audit.json')['episodes']}
    require(set(original) == expected, 'Original audit differs from training split')
    entries = collection['successful_episodes']
    actual = {key(e) for e in entries}
    require(len(actual) == len(entries) and actual <= expected, 'Duplicate or unknown seed')
    evidence = [audit_case(e, original[key(e)]) for e in entries]
    return master, evidence, expected - actual, digest(master_path)


def assemble(out):
    source = ASSEMBLER.read_text()
    expected = load(V17 / 'plan.json')['source_sha256'][str(ASSEMBLER)]
    require(digest(ASSEMBLER) == expected, 'Frozen assembler changed')
    # Candidate artifacts remain unpublished until Zarr payload verification finishes.
    source = source.replace('ready_training_manifest.json', 'candidate_training_manifest.json')
    source = source.replace('training_dataset_config.json', 'candidate_training_dataset_config.json')
    scope = {'__name__': 'candidate_assembly'}
    exec(compile(source, str(ASSEMBLER), 'exec'), scope)
    before = sys.argv
    try:
        sys.argv = [str(ASSEMBLER), '--collection-root', str(out)]
        scope['main']()
    finally:
        sys.argv = before


def check_stores(out, master, evidence):
    candidate = load(out / 'candidate_training_manifest.json')
    require(candidate['training_trajectories'] == 150, 'Candidate count mismatch')
    by_key = {key(e): e for e in evidence}
    originals = {d['item']: d for d in master['datasets']}
    require(len(candidate['datasets']) == len(originals)
            and {d['item'] for d in candidate['datasets']} == set(originals), 'Candidate item set mismatch')
    for d in candidate['datasets']:
        original = originals[d['item']]
        for name in ('train_seeds', 'validation_zarr', 'validation_seeds'):
            require(d[name] == original[name], f'Split metadata changed: {d["item"]}, {name}')
        require(Path(d['validation_zarr']).is_dir(), f'Missing validation store: {d["item"]}')
        z = zarr.open(d['train_zarr'], mode='r')
        start = 0
        ends, phases = [], []
        for seed in d['train_seeds']:
            e = by_key[(d['item'], seed)]
            path = Path(e['case']) / 'recording.npz'
            require(digest(path) == e['sha256'], f'Recording changed during assembly: {path}')
            end = start + e['frames']
            with np.load(path, allow_pickle=False) as src:
                for name in ARRAYS:
                    require(np.array_equal(z[f'data/{name}'][start:end], src[name]),
                            f'Zarr payload changed: {d["item"]} {seed} {name}')
            ends.append(end)
            phases.append([start + x for x in e['phase_starts']])
            start = end
        require(np.array_equal(z['meta/episode_ends'][:], ends)
                and np.array_equal(z['meta/phase_starts'][:], phases), 'Zarr boundaries changed')
        require(start == d['frames'] and all(len(z[f'data/{k}']) == start for k in ARRAYS),
                f'Zarr frame counts changed: {d["item"]}')
    candidate['normalizer'] = ('Scratch: fit on these train-only stores. Warm: preserve checkpoint normalization '
                               'or validate an explicit affine adaptation; do not silently replace it.')
    candidate['full_zarr_content_verified'] = True
    return candidate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--collection', type=Path, required=True)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    manifest = load(args.collection)
    master, evidence, missing, master_hash = ready_evidence(manifest)
    result = dict(verified=len(evidence), counts=Counter(e['item'] for e in evidence),
                  frames=sum(e['frames'] for e in evidence), missing=sorted(missing),
                  master_manifest_sha256=master_hash)
    print(json.dumps(result), flush=True)
    if args.output is None:
        return
    require(not missing and manifest['ready_for_zarr_assembly'] is True, 'Not all 150 replays verified')
    out = args.output.resolve()
    require(out.parent == DATA.resolve() and out.name.startswith('unified_ready_'),
            'Output must be a fresh verified dataset directory')
    with (ROOT / 'data/after_contact_collection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        required = MIN_FREE + sum((Path(e['case']) / 'recording.npz').stat().st_size for e in evidence)
        require(shutil.disk_usage(DATA).free >= required, 'Insufficient free space before assembly')
        out.mkdir()
        save(out / 'collection_manifest.json', manifest)
        save(out / 'replay_verification_inventory.json', {**result, 'episodes': evidence})
        assemble(out)
        candidate = check_stores(out, master, evidence)
        require(digest(ROOT / 'data/multi5_training_manifest.json') == master_hash,
                'Source split changed during assembly')
        save(out / 'training_dataset_config.json', load(out / 'candidate_training_dataset_config.json'))
        save(out / 'ready_training_manifest.json', candidate)
        print(json.dumps({'ready': True, 'output': str(out), **result}), flush=True)


if __name__ == '__main__':
    main()
