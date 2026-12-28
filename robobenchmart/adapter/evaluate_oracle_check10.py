"""Fresh 2-model x 5-item x 10 fixed-seed oracle diagnostic, independent of baseline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time


ROOT = Path(__file__).resolve().parent
DEX = Path.home() / 'robot/dexgraspvla'
RBM = Path.home() / 'robot/RoboBenchMart'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n'); temp.replace(path)


def summarize(rows, expected):
    ids = [r['seed'] for r in rows]
    if len(ids) != len(set(ids)) or not set(ids) <= set(expected):
        raise ValueError('Unexpected or duplicate validation seed')
    normal = [r for r in rows if r.get('status') != 'exception']
    targeted = lambda r: all(r.get(k) is True for k in (
        'success','environment_success','body_lock_valid','is_obj_placed',
        'grounded_target_grasped','grounded_target_placed','grounded_target_released'))
    return dict(completed=len(normal), expected=len(expected),
                environment_successes=sum(r.get('success') is True for r in normal),
                designated_grasp_and_place_successes=sum(targeted(r) for r in normal),
                legacy_positive_lift_strict_successes=sum(r.get('verified_full_success') is True for r in normal),
                grasped_anytime=sum(r.get('grounded_target_grasped') is True for r in normal),
                verified_lift_stage=sum(r.get('verified_grasp_stage') is True for r in normal),
                infrastructure_errors=[dict(seed=r['seed'],error=r.get('error')) for r in rows if r.get('status')=='exception'])


def results(group):
    path=group/'results_oracle.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def main():
    import fcntl
    parser=argparse.ArgumentParser()
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    lock=(output/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    shared=(ROOT/'data/after_contact_collection.lock').open('a');fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (output/'STOP').exists(): raise RuntimeError('Stop marker present')
    baseline=json.loads((args.baseline/'protocol.json').read_text())
    for model in baseline['models'].values():
        if sha(model['path'])!=model['sha256']:raise ValueError('Exported controller changed')
    specs={}
    for item,spec in baseline['items'].items():
        if sha(spec['manifest'])!=spec['manifest_sha256']:raise ValueError('Validation manifest changed')
        data=json.loads(Path(spec['manifest']).read_text())
        seeds=[int(e['seed']) for e in data['validation']['episodes']][:10]
        if seeds!=spec['seeds'][:10] or len(set(seeds))!=10:
            raise ValueError('Not the first 10 pre-fixed validation seeds')
        if set(seeds)&{int(e['seed']) for e in data['train']['episodes']}:
            raise ValueError('Train/validation leakage')
        specs[item]={**spec,'seeds':seeds}
    source=(args.baseline/'eval_latest_fixed_arm.py').read_text()
    if sha(args.baseline/'eval_latest_fixed_arm.py')!=baseline['derived_eval_sha256']:
        raise ValueError('Pinned baseline evaluator changed')
    needle='render_mode="rgb_array", obs_mode='
    if source.count(needle)!=1:raise ValueError('Unexpected renderer declaration')
    source=source.replace(needle,'render_backend="cuda:0", '+needle)
    derived=output/'eval_oracle_fixed_arm.py'
    if derived.exists() and derived.read_text()!=source:raise ValueError('Derived evaluator changed')
    derived.write_text(source)
    protocol=dict(models=baseline['models'],items=specs,mask_mode='oracle',total_rollouts=100,
        per_model_per_item=10,source_baseline=str(args.baseline.resolve()),
        source_evaluator_sha256=baseline['derived_eval_sha256'],derived_evaluator_sha256=sha(derived),
        renderer='cuda:0 within single-GPU CUDA_VISIBLE_DEVICES per lane',
        controller_server_sha256=sha(ROOT/'latest_oracle_controller_server.py'),
        frontend_bypassed=['Qwen','SAM','Cutie'],per_frame_designated_instance_GT=True,
        checkpoint_parameters_changed=False,controller_training_resumed=False,
        official_score=False,robot='fixed-base fixed-torso Fetch 7+1',
        success_rule='Original environment + fixed body; separately designated target grasped, placed and released. Legacy positive upward lift is supplementary only.',
        no_policy_retry=True,no_success_based_seed_stop=True,action_chunk=4,horizon=500,
        control_step_alignment='current RGB/current GT mask -> next absolute 7+1 joint target',
        validation_episodes_freshly_rerun=True)
    if (output/'protocol.json').exists() and json.loads((output/'protocol.json').read_text())!=protocol:
        raise ValueError('Existing diagnostic protocol differs')
    save(output/'protocol.json',protocol)
    gpu_text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    if any(line.strip().isdigit() for line in gpu_text.splitlines()):
        raise RuntimeError('GPU compute owner exists; do not share or stop another task')
    state=dict(status='running',total_expected=100,groups={},lanes={})
    mutex=threading.Lock();stop=threading.Event()
    def persist():save(output/'queue_status.json',state)
    def child_stop(child):
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL);child.wait()
    def interrupted(*_):stop.set()
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    def wait_child(child):
        while child.poll() is None:
            if stop.is_set() or (output/'STOP').exists():
                child_stop(child);raise RuntimeError('User stopped this diagnostic')
            time.sleep(2)
        if child.returncode:raise RuntimeError('Child failed; inspect preserved stage logs')
    def lane(variant,gpu,port):
        policy=None
        simulation=None
        env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
             'XFORMERS_DISABLED':'1','PYTHONDONTWRITEBYTECODE':'1',
             'PYTHONPATH':os.pathsep.join(map(str,[ROOT,DEX,DEX/'scripts']))}
        try:
            model=baseline['models'][variant]
            policy_dir=output/(variant+'_policy');policy_dir.mkdir(exist_ok=True)
            with (policy_dir/'policy.log').open('ab',buffering=0) as log:
                command=[str(DEX/'venvs/dexgraspvla-full/bin/python'),'-u','-B',str(ROOT/'latest_oracle_controller_server.py'),
                         '--checkpoint',model['path'],'--port',str(port),'--device','cuda:0']
                # Refuse to overwrite a live or pre-existing listener.
                with socket.socket() as probe:probe.bind(('127.0.0.1',port))
                policy=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            save(policy_dir/'launch.json',dict(pid=policy.pid,command=command))
            deadline=time.monotonic()+600
            while True:
                if policy.poll() is not None:raise RuntimeError('Oracle controller startup failed')
                try:
                    with socket.create_connection(('127.0.0.1',port),timeout=1):break
                except OSError:pass
                if time.monotonic()>deadline:raise RuntimeError('Oracle controller startup timed out')
                if stop.is_set():raise RuntimeError('User stop')
                time.sleep(2)
            for item,spec in specs.items():
                group=output/f'{variant}_{item}_oracle10';group.mkdir(exist_ok=True)
                summary=summarize(results(group),spec['seeds'])
                if summary['infrastructure_errors']:raise RuntimeError('Prior exception retained; manual audit required')
                if summary['completed']==10:continue
                with mutex:state['lanes'][variant]=dict(status='running',gpu=gpu,item=item);persist()
                command=[str(RBM/'.venv/bin/python'),'-u','-B',str(derived),'--scene-dir',spec['scene'],
                    '--env-id',spec['env_id'],'--seeds-json',spec['seeds_json'],
                    '--validation-manifest',spec['manifest'],'--output',str(group),
                    '--mask-mode','oracle','--policy-port',str(port),'--first','0','--count','10',
                    '--save-video','--video-size','512','--highres-grounding','--audit-targets',
                    '--audit-stride','1','--save-audit-masks','--verified-video-mode','--fail-fast']
                if item in ['nestle','slam']:command.append('--no-debug-seed')
                with (group/'eval.log').open('ab',buffering=0) as log:
                    simulation=subprocess.Popen(command,env=env,cwd=RBM,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                save(group/'launch.json',dict(pid=simulation.pid,command=command))
                wait_child(simulation);simulation=None
                data=results(group);summary=summarize(data,spec['seeds'])
                if summary['completed']!=10 or summary['infrastructure_errors']:
                    raise RuntimeError('Incomplete fixed seed group')
                for row in data:
                    hz=row['source_control_hz']
                    raw=group/f"seed_{row['seed']:06d}_oracle.mp4"
                    clip=group/f"seed_{row['seed']:06d}_oracle_rgb_30fps.mp4"
                    with (group/'video_export.log').open('ab') as log:
                        subprocess.run(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-i',str(raw),
                            '-vf',f'setpts={30/hz}*PTS,fps=30','-c:v','libx264','-threads','1','-preset','fast',
                            '-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(clip)],
                            stdout=log,stderr=subprocess.STDOUT,check=True)
                save(group/'summary.json',summary)
                with mutex:state['groups'][group.name]=summary;persist()
            with mutex:state['lanes'][variant]=dict(status='complete',gpu=gpu);persist()
        except Exception as exc:
            with mutex:state['lanes'][variant]=dict(status='blocked',gpu=gpu,error=repr(exc));persist()
        finally:
            child_stop(simulation);child_stop(policy)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(lane,'scratch',0,19101),pool.submit(lane,'warm',1,19102)]
        for future in futures:future.result()
    with mutex:
        state['status']='complete' if len(state['groups'])==10 and all(x['status']=='complete' for x in state['lanes'].values()) else 'blocked'
        persist()
    return 0 if state['status']=='complete' else 1


if __name__=='__main__':
    raise SystemExit(main())
