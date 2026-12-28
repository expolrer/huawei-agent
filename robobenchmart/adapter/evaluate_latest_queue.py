"""Matched five-item evaluation, one filmed pilot round followed by all 50 seeds."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DEX = Path.home() / 'robot/dexgraspvla'
RBM = Path.home() / 'robot/RoboBenchMart'
ITEMS = {
    'fanta': ('PickToBasketContFantaEnv', 'Fanta Sabor Naranja 2L bottle'),
    'nivea': ('PickToBasketContNiveaEnv', 'Nivea Body Milk bottle'),
    'stars': ('PickToBasketContStarsEnv', 'Nestle Honey Stars cereal box'),
    'nestle': ('PickToBasketContNestleEnv', 'Nestle Fitness Chocolate Cereals box'),
    'slam': ('PickToBasketContSlamEnv', 'SLAM luncheon meat can'),
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def planner_ready():
    try:
        with urlopen('http://127.0.0.1:18001/v1/models', timeout=2) as f:
            return any(x['id'] == 'Qwen3-VL-4B-Instruct' for x in json.load(f)['data'])
    except (OSError, ValueError, KeyError):
        return False


def gpu_available():
    text = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True)
    if any(line.strip().isdigit() for line in text.splitlines()):
        return False
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True)
    return len(text.splitlines()) == 2 and all(int(x) >= 18000 for x in text.splitlines())


def rows(group, mode):
    p = group / f'results_{mode}.jsonl'
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def group_summary(group, mode, seeds):
    data = rows(group, mode)
    done = [x['seed'] for x in data]
    assert len(set(done)) == len(done) and set(done) <= set(seeds)
    return dict(completed=len(data), expected=50, environment_successes=sum(x.get('success') is True for x in data),
                verified_full_successes=sum(x.get('verified_full_success') is True for x in data),
                grasp_stage_only=sum(x.get('verified_grasp_stage') is True and x.get('verified_full_success') is not True for x in data),
                infrastructure_errors=sum(x.get('status') == 'exception' for x in data),
                initial_target_correct=sum((x.get('initial_target_audit', {}).get('sku_best_instance', {}).get('iou') or 0) >= .5 for x in data))


def write_pilot_video(group, result, variant, item, mode, output):
    import cv2
    import numpy as np
    from verified_video_metrics import mask_box
    seed = result['seed']
    source = group / f'seed_{seed:06d}_{mode}.mp4'
    audit = group / f'seed_{seed:06d}_{mode}_audit_masks.npz'
    with np.load(audit, allow_pickle=False) as d:
        masks, steps = d['masks'], d['steps']
    assert np.array_equal(steps, np.arange(len(masks)))
    cap = cv2.VideoCapture(str(source))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    assert len(frames) == len(masks) and frames
    hz = result['source_control_hz']
    dest = output / 'pilot_videos'
    dest.mkdir(exist_ok=True)
    status = ('FULL_SUCCESS' if result.get('verified_full_success') else
              'LIFT_ONLY_NOT_FULL_SUCCESS' if result.get('verified_grasp_stage') else 'TASK_FAILED')
    exports = []
    for annotated in [False, True]:
        p = dest / f'{variant}_{item}_{mode}_seed{seed}_{"annotated" if annotated else "rgb"}_30fps.mp4'
        h, w = frames[0].shape[:2]
        process = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
                                    '-pix_fmt', 'bgr24', '-s', f'{w}x{h+64}', '-r', '30', '-i', '-',
                                    '-an', '-c:v', 'libx264', '-threads', '1', '-preset', 'fast', '-crf', '20',
                                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(p)], stdin=subprocess.PIPE)
        try:
            count = max(1, int(np.ceil(len(frames) * 30 / hz)))
            for index in range(count):
                j = min(len(frames) - 1, int(index * hz / 30))
                frame = frames[j].copy()
                if annotated:
                    for channel, color, offset in [(0, (0, 220, 255), 0), (1, (70, 230, 70), 0), (2, (70, 230, 70), w//2)]:
                        box = mask_box(masks[j, ..., channel])
                        if box is not None:
                            x1,y1,x2,y2 = np.asarray(box) * [w/512,h/256,w/512,h/256]
                            cv2.rectangle(frame,(round(x1)+offset,round(y1)),(round(x2)+offset,round(y2)),color,2)
                canvas = np.zeros((h+64,w,3),np.uint8);canvas[64:]=frame
                cv2.putText(canvas,f'{variant} | {item} | {mode} | {status}',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.48,(240,240,240),1)
                label = 'yellow: policy mask; green: GT audit ONLY' if annotated else 'RGB without target annotations'
                cv2.putText(canvas,label,(8,49),cv2.FONT_HERSHEY_SIMPLEX,.48,(240,240,240),1)
                process.stdin.write(canvas.tobytes())
        finally:
            process.stdin.close()
        assert process.wait() == 0
        exports.append(dict(path=str(p),sha256=sha(p),fps=30))
    save(dest/f'{variant}_{item}_{mode}.json',dict(result=result, exports=exports,
         mask_labels='Oracle is privileged; green wrist/head boxes are audit overlays, not tracker predictions'))
    return exports


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    lock=(output/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    global_lock=(ROOT/'data/after_contact_collection.lock').open('a');fcntl.flock(global_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=dict(status='preflight',pid=os.getpid(),active=None,groups={},pilot_videos=[])
    save(output/'queue_status.json',state)
    bundle=args.bundle.resolve()
    receipt=json.loads((bundle/'EXPORT_COMPLETE_VERIFIED.json').read_text())
    assert receipt['complete']
    models={}
    for variant in ['scratch','warm']:
        p=bundle/'force/deployment'/variant/'model.pt'
        expected=next(v for k,v in receipt['model_files_verified'].items() if k.replace('\\','/').endswith(f'/deployment/{variant}/model.pt'))
        assert p.stat().st_size==expected['bytes'] and sha(p)==expected['sha256']
        progress=json.loads((p.parent/'progress.json').read_text())
        models[variant]=dict(path=str(p),sha256=expected['sha256'],progress=progress)
        print('VERIFIED_MODEL',variant,progress,flush=True)
    specs={}
    for item,(env_id,product) in ITEMS.items():
        manifest=ROOT/'data'/('fanta_100' if item=='fanta' else item+'_75')/'split_manifest.json'
        if item=='fanta':
            manifest=ROOT/'data/fanta_100/validation_preparation_v2/split_manifest.json'
        data=json.loads(manifest.read_text());validation=data['validation']['episodes']
        seeds=[int(x['seed']) for x in validation]
        assert len(set(seeds))==50 and not set(seeds)&{int(x['seed']) for x in data['train']['episodes']}
        if 'train_layouts' in data:assert not set(data['train_layouts'])&set(data['validation_layouts'])
        scene=RBM/'demo_envs/pick_to_basket' if item=='fanta' else Path(data['validation_scene_dir'])
        seeds_json=ROOT/'data/ood_8scenes_248seeds.json' if item in ['nestle','slam'] else RBM/f'demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_{item}_248traj_4workers.json'
        assert scene.is_dir() and seeds_json.is_file()
        from evaluation_setup import load_preparation_commands,load_preparation_target_actor
        for entry in validation:
            load_preparation_commands(entry['npz'],int(entry['seed']),env_id,scene)
            assert load_preparation_target_actor(entry['npz'])
        specs[item]=dict(manifest=str(manifest),manifest_sha256=sha(manifest),seeds=seeds,
                         scene=str(scene),seeds_json=str(seeds_json),env_id=env_id,product=product)
    catalog=ROOT/'assets/remaining_items_catalog_20261027'
    for item in ITEMS:
        assert (catalog/f'{item}_reference.png').is_file()
        assert list(catalog.glob(f'{item}_reference*_template.png'))
    source=(ROOT/'eval_fixed_arm.py').read_text()
    old='if args.verified_video_mode and step == 0 and not tracking_verdict(audit_rows)["passed"]:'
    assert source.count(old)==1
    derived=output/'eval_latest_fixed_arm.py'
    # Ground truth stays read-only: diagnostic mask quality must not stop the policy.
    derived.write_text(source.replace(old,'if False:  # GT audits never gate automatic policy actions'))
    protocol=dict(models=models,items=specs,modes=['auto','oracle'],total_rollouts=1000,
                  pilot_round_rollouts=20,pilot_seeds_reused_in_full_evaluation=True,per_item_per_variant_per_mode=50,
                  training_remains_paused=True,official_score=False,robot='fixed-base fixed-torso Fetch 7+1',
                  full_pipeline='Qwen3-VL-4B + training RGB catalog + SAM + Cutie + controller; RGB tracking guard for Slam',
                  no_success_based_early_stop=True,ground_truth_audit_does_not_gate_auto_actions=True,
                  no_failure_retry_or_replanning=True,source_eval_sha256=sha(ROOT/'eval_fixed_arm.py'),
                  derived_eval_sha256=sha(derived),catalog={p.name:sha(p) for p in catalog.glob('*.png')})
    prior=output/'protocol.json'
    if prior.exists():assert json.loads(prior.read_text())==protocol
    save(prior,protocol)
    python=DEX/'venvs/dexgraspvla-full/bin/python'
    env=os.environ.copy();env.update(XFORMERS_DISABLED='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                                     PYTHONPATH=str(ROOT)+':'+str(DEX)+':'+str(DEX/'scripts'),PYTHONDONTWRITEBYTECODE='1')
    for variant in models:
        with (output/f'{variant}_cpu_preflight.log').open('a') as log:
            subprocess.run([str(python),str(ROOT/'latest_controller_server.py'),'--cpu-check',models[variant]['path']],env=dict(env,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=subprocess.STDOUT,check=True)
        print('CPU_PREFLIGHT_PASSED',variant,flush=True)
    state['status']='waiting_for_free_gpus';save(output/'queue_status.json',state)
    while not gpu_available():time.sleep(30)
    qwen=None
    owned=[]
    def stop_child(child):
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL);child.wait()
    def terminate(signum,frame):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,terminate)
    try:
        if not planner_ready():
            state['status']='starting_qwen';save(output/'queue_status.json',state)
            with (output/'qwen.log').open('a') as log:
                qwen=subprocess.Popen(['bash',str(DEX/'scripts/start_qwen3vl4b_planner.sh'),'0','18001'],env=env,
                                       stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            owned.append(qwen)
            deadline=time.monotonic()+900
            while not planner_ready():
                if qwen.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Qwen startup failed')
                time.sleep(2)
        for count in [1,50]:
            for item,spec in specs.items():
                for variant,model in models.items():
                    for mode in ['auto','oracle']:
                        group=output/f'{variant}_{item}_{mode}50';group.mkdir(exist_ok=True)
                        summary=group_summary(group,mode,spec['seeds'])
                        assert not summary['infrastructure_errors']
                        if summary['completed']>=count:continue
                        state.update(status='pilot_round' if count==1 else 'full_evaluation',active=dict(item=item,variant=variant,mode=mode,count=count))
                        save(output/'queue_status.json',state);print('START',state['active'],flush=True)
                        pipe=group/f'pipeline_pass{count}';pipe.mkdir(exist_ok=True)
                        policy_cmd=[str(python),'-u',str(ROOT/'latest_controller_server.py'),'--checkpoint',model['path'],
                                    '--gpu','0','--port','19081','--mask-mode',mode,
                                    '--sam-checkpoint',str(DEX/'assets/full_pipeline_weights/sam_vit_h_4b8939.pth'),
                                    '--task-prompt',f"Pick up the {spec['product']} from the shelf and place it in the basket.",
                                    '--planner-base-url','http://127.0.0.1:18001/v1','--log-dir',str(pipe),
                                    '--grounding-v3-catalog',str(catalog),'--grounding-v3-item',item]
                        child_env=dict(env,CUDA_VISIBLE_DEVICES='1',FETCH_POLICY_DETERMINISTIC_ACTIONS='1')
                        with (pipe/'policy.log').open('a') as log:
                            policy=subprocess.Popen(policy_cmd,env=child_env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
                        owned.append(policy)
                        try:
                            import socket
                            deadline=time.monotonic()+600
                            while True:
                                if policy.poll() is not None:raise RuntimeError('Policy startup failed; inspect '+str(pipe/'policy.log'))
                                try:
                                    with socket.create_connection(('127.0.0.1',19081),timeout=1):break
                                except OSError:pass
                                if time.monotonic()>deadline:raise RuntimeError('Policy startup timed out')
                                time.sleep(2)
                            cmd=[str(RBM/'.venv/bin/python'),'-u',str(derived),'--scene-dir',spec['scene'],
                                 '--seeds-json',spec['seeds_json'],'--env-id',spec['env_id'],'--output',str(group),
                                 '--validation-manifest',spec['manifest'],'--mask-mode',mode,'--policy-port','19081',
                                 '--first','0','--count',str(count),'--save-video','--video-size','512','--highres-grounding',
                                 '--audit-targets','--audit-stride','1','--save-audit-masks','--verified-video-mode','--fail-fast']
                            if item in ['nestle','slam']:cmd.append('--no-debug-seed')
                            with (group/'eval.log').open('a') as log:
                                simulation=subprocess.Popen(cmd,env=child_env,cwd=RBM,stdout=log,stderr=subprocess.STDOUT,
                                                            stdin=subprocess.DEVNULL,start_new_session=True)
                            owned.append(simulation)
                            if simulation.wait()!=0:raise RuntimeError('Simulation failed; inspect '+str(group/'eval.log'))
                        finally:stop_child(policy)
                        summary=group_summary(group,mode,spec['seeds']);assert summary['completed']==count and not summary['infrastructure_errors']
                        state['groups'][group.name]=summary
                        if count==1:
                            exports=write_pilot_video(group,rows(group,mode)[0],variant,item,mode,output)
                            state['pilot_videos'].extend(exports)
                        save(output/'queue_status.json',state);print('RESULT',group.name,summary,flush=True)
            if count==1:
                state.update(status='pilot_round_complete',active=None);save(output/'queue_status.json',state)
                print('PILOT_ROUND_COMPLETE',flush=True)
        state.update(status='complete',active=None);save(output/'queue_status.json',state)
    except BaseException as exc:
        state.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc))
        save(output/'queue_status.json',state);raise
    finally:
        for child in reversed(owned):stop_child(child)


if __name__=='__main__':
    try:
        main()
    except BaseException as exc:
        if '--output' in sys.argv:
            p=Path(sys.argv[sys.argv.index('--output')+1])/'queue_status.json'
            if p.exists():
                state=json.loads(p.read_text())
                state.update(status='failed',error=repr(exc))
                save(p,state)
        raise
