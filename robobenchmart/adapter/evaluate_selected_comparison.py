"""Fixed-seed oracle comparison using existing deployment and simulator code."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import io
import os
from pathlib import Path
import queue
import signal
import shutil
import socket
import subprocess
import threading
import time
import uuid

from evaluate_oracle_check10 import sha, save, summarize, results

ROOT = Path(__file__).resolve().parent
DEX = Path.home() / 'robot/dexgraspvla'
RBM = Path.home() / 'robot/RoboBenchMart'


def designated_success(row):
    return all(row.get(k) is True for k in ['success', 'environment_success',
        'body_lock_valid', 'is_obj_placed', 'grounded_target_grasped',
        'grounded_target_placed', 'grounded_target_released'])


def complete_result_rows(group):
    path = group/'results_oracle.jsonl'
    if not path.exists():
        return []
    # The other lane may be appending a row while a comparison is refreshed.
    return [json.loads(line) for line in path.read_text().splitlines(keepends=True)
            if line.endswith('\n') and line.strip()]


def write_comparison(output, models, items):
    rows = []
    for variant, model in models.items():
        for item, spec in items.items():
            data = complete_result_rows(output/f'{variant}_{item}_oracle10')
            stats = summarize(data,spec['seeds'])
            n = stats['completed']
            rows.append(dict(model=variant,item=item,completed=n,expected=10,
                environment_successes=stats['environment_successes'],
                target_pick_place_successes=stats['designated_grasp_and_place_successes'],
                environment_success_rate=stats['environment_successes']/n if n else None,
                target_pick_place_success_rate=stats['designated_grasp_and_place_successes']/n if n else None,
                infrastructure_exceptions=len(stats['infrastructure_errors']),
                completed_training_epochs=model['progress']['epoch']))
    save(output/'comparison.json',dict(rows=rows,final=all(x['completed']==10 for x in rows),
                                     note='Partial rows are provisional; exceptions excluded, fixed seeds not replaced'))
    stream = io.StringIO()
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    temp = output/'comparison.csv.tmp'; temp.write_text(stream.getvalue()); temp.replace(output/'comparison.csv')


def check_masks(group, row):
    path = group / f"seed_{row['seed']:06d}_oracle_target_audit.jsonl"
    audits = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    if [a['step'] for a in audits] != list(range(row['steps'] + 1)):
        raise ValueError('Missing current-frame or terminal-frame audit')
    for audit in audits:
        selected = audit['selected']
        if selected['iou'] is not None and abs(selected['iou'] - 1) > 1e-7:
            raise ValueError('Oracle mask does not equal designated-instance GT')
    return dict(frames=len(audits), visible_frames=sum(a['selected']['iou'] is not None for a in audits),
                visible_iou_exactly_one=True, terminal_frame_saved=True)


def export_videos(group, row):
    import cv2
    import numpy as np
    seed = row['seed']
    raw = group / f'seed_{seed:06d}_oracle.mp4'
    rgb = group / f'seed_{seed:06d}_oracle_rgb_30fps.mp4'
    marked = group / f'seed_{seed:06d}_oracle_gt_30fps.mp4'
    hz = row['source_control_hz']
    with (group / 'video_export.log').open('ab') as log:
        subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
            '-i', str(raw), '-vf', f'setpts={30/hz}*PTS,fps=30', '-c:v', 'libx264',
            '-threads', '1', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(rgb)], stdout=log, stderr=log, check=True)
        with np.load(group / f'seed_{seed:06d}_oracle_audit_masks.npz', allow_pickle=False) as data:
            masks = data['masks']
            assert np.array_equal(data['steps'], np.arange(len(masks)))
        cap = cv2.VideoCapture(str(raw))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        encoder = subprocess.Popen(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{height+48}', '-r', str(hz),
            '-i', '-', '-vf', 'fps=30', '-c:v', 'libx264', '-threads', '1', '-preset', 'fast',
            '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(marked)],
            stdin=subprocess.PIPE, stdout=log, stderr=log)
        index = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if index >= len(masks):
                    raise ValueError('Video/audit frame mismatch')
                for channel, offset in [(0, 0), (2, width // 2)]:
                    mask = cv2.resize(masks[index, ..., channel], (width // 2, height), interpolation=cv2.INTER_NEAREST)
                    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for contour in contours:
                        contour = contour.copy()
                        contour[:, 0, 0] += offset
                        cv2.drawContours(frame, [contour], -1, (70, 230, 70), 2)
                canvas = np.zeros((height+48, width, 3), np.uint8)
                canvas[48:] = frame
                label = 'TARGET_PICK_PLACE_SUCCESS' if designated_success(row) else 'TASK_NOT_COMPLETED'
                cv2.putText(canvas, f"seed {seed} | {label}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .48, (240,240,240), 1)
                cv2.putText(canvas, 'Head GT = policy input; wrist GT = audit only', (8, 38), cv2.FONT_HERSHEY_SIMPLEX, .48, (240,240,240), 1)
                encoder.stdin.write(canvas.tobytes())
                index += 1
        finally:
            cap.release()
            encoder.stdin.close()
            code = encoder.wait()
        if code or index != len(masks):
            raise ValueError('Incomplete annotated full-episode video')
    verified = []
    for path in [rgb, marked]:
        video = cv2.VideoCapture(str(path))
        fps = video.get(cv2.CAP_PROP_FPS)
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        readable, _ = video.read()
        video.set(cv2.CAP_PROP_POS_FRAMES, max(0, count-1))
        last_readable, _ = video.read()
        video.release()
        assert readable and last_readable and abs(fps-30) < .001
        assert abs(count - len(masks)*30/hz) <= 2
        verified.append(dict(path=str(path), fps=fps, frames=count, sha256=sha(path)))
    save(group / f'seed_{seed:06d}_video_verification.json',
         dict(videos=verified, terminal_frame_included=True, designated_success=designated_success(row),
              environment_success=row.get('environment_success'), mask_audit=check_masks(group, row)))


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    locks = []
    for p in [output/'queue.lock', ROOT/'data/after_contact_collection.lock']:
        f = p.open('a'); fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); locks.append(f)
    if (output/'STOP').exists():
        raise RuntimeError('Stop marker exists')
    models = json.loads(args.models.read_text())
    baseline = json.loads((args.baseline/'protocol.json').read_text())
    for spec in models.values():
        assert sha(spec['path']) == spec['sha256']
    items = {}
    for item, spec in baseline['items'].items():
        assert sha(spec['manifest']) == spec['manifest_sha256']
        split = json.loads(Path(spec['manifest']).read_text())
        seeds = [int(e['seed']) for e in split['validation']['episodes']][:10]
        assert seeds == spec['seeds'][:10] and len(set(seeds)) == 10
        assert not set(seeds) & {int(e['seed']) for e in split['train']['episodes']}
        items[item] = {**spec, 'seeds': seeds}
    source_path = args.baseline/'eval_latest_fixed_arm.py'
    assert sha(source_path) == baseline['derived_eval_sha256']
    source = source_path.read_text()
    old = 'render_mode="rgb_array", obs_mode='
    assert source.count(old) == 1
    source = source.replace(old, 'render_backend="cuda:0", '+old)
    old = 'grounded_audit_id = None'
    assert source.count(old) == 1
    source = source.replace(old, 'grounded_audit_id = audit_id if args.mask_mode == "oracle" else None')
    derived = output/'eval_selected_oracle.py'
    if derived.exists() and derived.read_text() != source:
        raise ValueError('Immutable evaluator differs')
    derived.write_text(source)
    protocol = dict(models=models, items=items, total_rollouts=len(models)*len(items)*10,
        mask_mode='oracle', per_model_per_item=10, renderer='lane-local cuda:0',
        evaluator_sha256=sha(derived), source_evaluator_sha256=baseline['derived_eval_sha256'],
        controller_sha256=sha(ROOT/'latest_oracle_controller_server.py'),
        loader_sha256=sha(ROOT/'latest_controller_server.py'), queue_sha256=sha(Path(__file__)),
        action_chunk=4, horizon=500, retries=False, success_based_early_stop=False,
        task='fixed-base fixed-torso single-arm Fetch 7+1', official_score=False,
        frontend='bypassed Qwen/SAM/Cutie; current designated-instance head GT mask',
        audit_correction='Oracle target identity known even if invisible initially; no IoU-based reassignment needed',
        metrics=['environment_success', 'designated_target_grasp_place_release', 'grasp_stage_only'],
        video='full head+wrist episode through terminal frame, pure RGB and GT overlay, real-time 30fps')
    if (output/'protocol.json').exists() and json.loads((output/'protocol.json').read_text()) != protocol:
        raise ValueError('Existing protocol differs')
    save(output/'protocol.json', protocol)
    apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    if any(x.strip().isdigit() for x in apps.splitlines()):
        raise RuntimeError('GPU compute owner exists; no sharing or interruption authorized')
    owner = 'selected-oracle-'+uuid.uuid4().hex
    state = dict(status='running', owner_token=owner, total_expected=protocol['total_rollouts'], groups={}, lanes={})
    mutex = threading.Lock(); stop = threading.Event(); jobs = queue.Queue()
    for variant in models:
        for item in items:
            jobs.put((variant, item))
    def persist():
        save(output/'queue_status.json', state)
        write_comparison(output,models,items)
    def owned_stop(child):
        if child is None or child.poll() is not None:
            return
        for p in Path('/proc').iterdir():
            if not p.name.isdigit(): continue
            try:
                if os.getpgid(int(p.name)) != child.pid: continue
                env = dict(x.split(b'=',1) for x in (p/'environ').read_bytes().split(b'\0') if b'=' in x)
                if env.get(b'FORCE_OWNER_TOKEN',b'').decode() != owner:
                    raise RuntimeError('Refusing to signal a foreign process group')
            except (FileNotFoundError, ProcessLookupError): pass
        os.killpg(child.pid, signal.SIGTERM)
        try: child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL); child.wait()
    def wait_child(child):
        while child.poll() is None:
            if stop.is_set() or (output/'STOP').exists():
                owned_stop(child); raise RuntimeError('Queue stop requested')
            time.sleep(2)
        if child.returncode: raise RuntimeError('Child failed; inspect preserved logs')
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    def lane(gpu, port):
        policy = simulation = None; current = None
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES':str(gpu), 'OMP_NUM_THREADS':'2',
            'MKL_NUM_THREADS':'2', 'XFORMERS_DISABLED':'1', 'PYTHONDONTWRITEBYTECODE':'1',
            'FORCE_OWNER_TOKEN':owner, 'PYTHONPATH':os.pathsep.join(map(str,[ROOT,DEX,DEX/'scripts']))}
        try:
            while not stop.is_set():
                try: variant, item = jobs.get_nowait()
                except queue.Empty: break
                if current != variant:
                    owned_stop(policy); policy = None
                    d = output/(f'lane{gpu}_{variant}_policy'); d.mkdir(exist_ok=True)
                    with socket.socket() as probe: probe.bind(('127.0.0.1',port))
                    cmd = [str(DEX/'venvs/dexgraspvla-full/bin/python'),'-u','-B',str(ROOT/'latest_oracle_controller_server.py'),
                           '--checkpoint',models[variant]['path'],'--port',str(port),'--device','cuda:0']
                    with (d/'policy.log').open('ab',buffering=0) as log:
                        policy = subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    save(d/'launch.json',dict(pid=policy.pid,command=cmd,owner_token=owner))
                    deadline = time.monotonic()+600
                    while True:
                        if policy.poll() is not None: raise RuntimeError('Controller startup failed')
                        try:
                            with socket.create_connection(('127.0.0.1',port),timeout=1): break
                        except OSError: pass
                        if stop.is_set() or time.monotonic()>deadline: raise RuntimeError('Controller startup interrupted/timed out')
                        time.sleep(2)
                    current = variant
                spec = items[item]
                if shutil.disk_usage(output).free < 8*1024**3:
                    raise OSError('Low disk reserve; stop without removing existing results')
                group = output/f'{variant}_{item}_oracle10'; group.mkdir(exist_ok=True)
                summary = summarize(results(group),spec['seeds'])
                if summary['infrastructure_errors']: raise RuntimeError('Prior infrastructure exception retained')
                with mutex:
                    state['lanes'][str(gpu)] = dict(model=variant,item=item,status='running',policy_pid=policy.pid)
                    persist()
                if summary['completed'] != 10:
                    cmd = [str(RBM/'.venv/bin/python'),'-u','-B',str(derived),'--scene-dir',spec['scene'],
                        '--env-id',spec['env_id'],'--seeds-json',spec['seeds_json'],'--validation-manifest',spec['manifest'],
                        '--output',str(group),'--mask-mode','oracle','--policy-port',str(port),'--first','0','--count','10',
                        '--save-video','--video-size','512','--highres-grounding','--audit-targets','--audit-stride','1',
                        '--save-audit-masks','--verified-video-mode','--fail-fast']
                    if item in ['nestle','slam']: cmd.append('--no-debug-seed')
                    with (group/'eval.log').open('ab',buffering=0) as log:
                        simulation = subprocess.Popen(cmd,env=env,cwd=RBM,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    save(group/'launch.json',dict(pid=simulation.pid,command=cmd,owner_token=owner))
                    wait_child(simulation); simulation = None
                data = results(group); summary = summarize(data,spec['seeds'])
                if summary['completed'] != 10 or summary['infrastructure_errors']: raise RuntimeError('Incomplete fixed-seed group')
                for row in data:
                    if not (group/f"seed_{row['seed']:06d}_video_verification.json").exists():
                        export_videos(group,row)
                summary['environment_success_rate'] = summary['environment_successes']/10
                summary['designated_success_rate'] = summary['designated_grasp_and_place_successes']/10
                summary['full_episode_videos_verified'] = 20
                save(group/'summary.json',summary)
                with mutex: state['groups'][group.name] = summary; persist()
                jobs.task_done()
        except Exception as exc:
            stop.set()
            with mutex: state['lanes'][str(gpu)] = dict(status='blocked',error=repr(exc)); persist()
        finally:
            owned_stop(simulation); owned_stop(policy)
    persist()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(lane,0,19111),pool.submit(lane,1,19112)]
        for future in futures: future.result()
    state['status'] = 'complete' if len(state['groups'])==len(models)*len(items) else 'blocked'
    state['all_owned_children_exited'] = True
    persist()
    return 0 if state['status']=='complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
