"""Fair two-lane, fixed-seed diagnostics; first success is a case search, not a benchmark."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import socket
import subprocess
import threading
import time
import uuid

from evaluate_oracle_check10 import save, sha
from evaluate_selected_comparison import complete_result_rows, designated_success, export_videos
from stall_diagnostic_metrics import derive_stall_evaluator, planned_cases, stall_window
from chunk_trace_metrics import delivered_error

ROOT=Path(__file__).resolve().parent
DEX=Path.home()/'robot/dexgraspvla'
RBM=Path.home()/'robot/RoboBenchMart'


def foreign_apps(owner,gpu_uuid=None):
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],text=True)
    foreign=[]
    for line in raw.splitlines():
        if not line.strip():continue
        identity,pid,_=line.split(',',2)
        if gpu_uuid is not None and identity.strip()!=gpu_uuid:continue
        try:
            env=dict(x.split(b'=',1) for x in (Path('/proc')/pid.strip()/'environ').read_bytes().split(b'\0') if b'=' in x)
            if env.get(b'FORCE_OWNER_TOKEN',b'').decode()!=owner:foreign.append(line)
        except FileNotFoundError:pass
        except PermissionError:foreign.append(line)
    return foreign


def case_metrics(case,row,chunk):
    import numpy as np
    qs=[json.loads(x) for x in (case/'trace/queries.jsonl').read_text().splitlines() if x.strip()]
    blocks=[];prefix_motion=[];tail_motion=[]
    for q in qs:
        with np.load(q['trace_file'],allow_pickle=False) as d:
            a=d['action32'];blocks.append(a)
            delta=np.linalg.norm(a[:,:7]-d['robot_state'][:7],axis=1)
            if q['control_step']>=200:
                prefix_motion.append(float(delta[:chunk].max()))
                if chunk<32:tail_motion.append(float(delta[chunk:].max()))
    with np.load(case/f'seed_{row["seed"]:06d}_oracle_actions.npz',allow_pickle=False) as d:actual=d['full_actions']
    if delivered_error(blocks,actual,chunk)!=0:raise ValueError('Saved forecast prefix differs from delivered actions')
    steps=[json.loads(x) for x in (case/f'seed_{row["seed"]:06d}_step_evidence.jsonl').read_text().splitlines() if x.strip()]
    if [r['step'] for r in steps]!=list(range(1,row['steps']+1)):raise ValueError('Missing physical-step evidence')
    stalls=[stall_window(steps[:i]) for i in range(100,len(steps)+1,20)]
    return dict(forecast_prefix_max_error=0.0,queries=len(qs),
        last_stall_window=stall_window(steps),held_stall_windows=sum(x['stalled'] for x in stalls),
        late_tail_only_open_queries=sum(q['control_step']>=200 and q['opening_only_in_unexecuted_tail'] for q in qs),
        late_prefix_motion_mean_rad=float(np.mean(prefix_motion)) if prefix_motion else None,
        late_tail_motion_mean_rad=float(np.mean(tail_motion)) if tail_motion else None,
        note='A stall is diagnostic evidence, not a failure override or automatic action intervention')


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);args=p.parse_args()
    plan=json.loads(args.plan.read_text());out=args.plan.parent;primary=Path(plan['primary'])
    locks=[]
    for path in [out/'queue.lock',ROOT/'data/after_contact_collection.lock']:
        f=path.open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
    if (out/'status.json').exists() or (out/'STOP').exists():raise RuntimeError('Existing queue or stop marker; do not duplicate')
    for path,digest in plan['source_sha256'].items():
        if sha(Path(path))!=digest:raise RuntimeError('Pinned source changed: '+path)
    for dependency in ['chunk_counterfactual','release_v2']:
        base=ROOT/'audits'/dependency;s=json.loads((base/'status.json').read_text())
        if s['status']!='complete':raise RuntimeError('Earlier diagnostic not complete')
        launch=json.loads((base/'launch.json').read_text());proc=Path('/proc')/str(launch['pid'])
        if proc.exists() and proc.joinpath('stat').read_text().split(')')[-1].split()[19]==launch['start_ticks']:
            raise RuntimeError('Earlier agent still alive; do not overlap')
    if sha(primary/'protocol.json')!=plan['primary_protocol_sha256']:raise RuntimeError('Original protocol changed')
    protocol=json.loads((primary/'protocol.json').read_text())
    source=primary/'eval_selected_oracle.py'
    if sha(source)!=protocol['evaluator_sha256']:raise RuntimeError('Original evaluator changed')
    evaluator=out/'eval_stall_v3.py';evaluator.write_text(derive_stall_evaluator(source.read_text()))
    owner='zero-stall-'+uuid.uuid4().hex
    if foreign_apps(owner):raise RuntimeError('Other compute owners present; no sharing/preemption')
    groups={};items={}
    for item in ['stars','nivea','nestle']:
        spec=protocol['items'][item]
        if sha(Path(spec['manifest']))!=spec['manifest_sha256']:raise RuntimeError('Dataset manifest changed')
        split=json.loads(Path(spec['manifest']).read_text())
        seeds=[int(e['seed']) for e in split['validation']['episodes']]
        if seeds[:10]!=spec['seeds'] or set(seeds)&{int(e['seed']) for e in split['train']['episodes']}:
            raise RuntimeError('Fixed seed contract changed')
        items[item]={**spec,'seeds':seeds}
    for model in protocol['models']:
        if model=='warm_best':continue
        if sha(Path(protocol['models'][model]['path']))!=protocol['models'][model]['sha256']:
            raise RuntimeError('Model changed')
        for item in ['stars','nivea','nestle']:
            rows=complete_result_rows(primary/f'{model}_{item}_oracle10')
            if len(rows)!=10 or any(r.get('status')=='exception' for r in rows):raise RuntimeError('Original group incomplete')
            if not any(r.get('success') is True for r in rows):
                key=model+'_'+item
                groups[key]=dict(model=model,item=item,status='queued',attempts=0,environment_successes=0,
                    full_successes=0,found_case=None,original_successes=0,original_attempts=10)
    if len(groups)!=10:raise RuntimeError('Unexpected zero-group scope; inspect instead of silently changing targets')
    save(out/'protocol.json',dict(version='stall_v3',primary=str(primary),original_results_immutable=True,
        evaluator_sha256=sha(evaluator),source_sha256=plan['source_sha256'],models=protocol['models'],items=items,
        target_groups=groups,excluded_model='warm_best (new Warm best, 11 epochs)',mask_mode='oracle',
        planned_settings='First 10 fixed seeds: C16/500,C8/500,C32/500,C4/1000; then remaining 40: C16/500,C8/500,C32/500',
        successful_group_stops_search=True,all_prior_attempts_retained=True,not_a_benchmark_success_rate=True,
        no_action_retries=True,no_gripper_or_motion_override=True,source_control_hz=20,
        stop_rule='release_v2, success-only terminal deferred; explicit failure/truncation/drift preserved',
        success_rule='Unchanged designated grasp + current placement + release + environment success + body lock',
        no_post_release_settling_claim=True,max_wall_hours=48,min_disk_reserve_gib=8,
        exhausted_plan='Stop and report, never relabel failures or invent a guaranteed nonzero result'))
    state=dict(status='running',owner_token=owner,groups=groups,active={},cases={},started_at=time.time(),
               original_results_modified=False,diagnostic_case_search_not_benchmark=True)
    mutex=threading.RLock();stop=threading.Event();jobs=queue.Queue();deadline=time.monotonic()+48*3600
    for key in groups:jobs.put((key,0))
    plans={key:planned_cases(items[g['item']]['seeds']) for key,g in groups.items()}
    def persist():
        with mutex:state['updated_at']=time.time();save(out/'status.json',state)
    def owned_stop(child):
        if child is None or child.poll() is not None:return
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():continue
            try:
                if os.getpgid(int(proc.name))!=child.pid:continue
                env=dict(x.split(b'=',1) for x in (proc/'environ').read_bytes().split(b'\0') if b'=' in x)
                if env.get(b'FORCE_OWNER_TOKEN',b'').decode()!=owner:raise RuntimeError('Foreign process group; refuse signal')
            except (FileNotFoundError,ProcessLookupError):pass
        os.killpg(child.pid,signal.SIGTERM)
        try:child.wait(timeout=30)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
    signal.signal(signal.SIGTERM,lambda *_:stop.set());signal.signal(signal.SIGINT,lambda *_:stop.set())
    def check_stop():
        if stop.is_set() or (out/'STOP').exists():raise RuntimeError('Stop requested; owned children only')
        if time.monotonic()>deadline:raise RuntimeError('48-hour safety budget reached; no automatic extension')
        if shutil.disk_usage(out).free<8*1024**3:raise OSError('Disk reserve low; preserve evidence')
    def register(case,name,child,cmd):
        record=dict(pid=child.pid,start_ticks=(Path('/proc')/str(child.pid)/'stat').read_text().split(')')[-1].split()[19],
                    command=cmd,owner_token=owner)
        save(case/(name+'_launch.json'),record)
    def lane(gpu):
        policy=simulation=None;port=19410+gpu
        env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
            'XFORMERS_DISABLED':'1','PYTHONDONTWRITEBYTECODE':'1','FORCE_OWNER_TOKEN':owner,
            'PYTHONPATH':os.pathsep.join(map(str,[ROOT,DEX,DEX/'scripts']))}
        try:
            while not stop.is_set():
                try:key,index=jobs.get_nowait()
                except queue.Empty:break
                check_stop()
                if foreign_apps(owner,plan['gpu_uuids'][str(gpu)]):raise RuntimeError('New foreign GPU owner; no sharing')
                group=groups[key];config=plans[key][index];spec=items[group['item']]
                case_id=f'{key}_c{config["chunk"]:02d}_h{config["horizon"]:04d}_s{config["seed"]}'
                case=out/case_id;case.mkdir()
                with mutex:
                    group['status']='running';state['active'][str(gpu)]=dict(id=case_id,group=key,**config);persist()
                with socket.socket() as probe:probe.bind(('127.0.0.1',port))
                cmd=[str(DEX/'venvs/dexgraspvla-full/bin/python'),'-u','-B',str(ROOT/'trace_oracle_chunk_server.py'),
                     '--checkpoint',protocol['models'][group['model']]['path'],'--port',str(port),
                     '--chunk',str(config['chunk']),'--trace',str(case/'trace')]
                with (case/'policy.log').open('ab',buffering=0) as log:
                    policy=subprocess.Popen(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                register(case,'policy',policy,cmd);startup=time.monotonic()+600
                while True:
                    check_stop()
                    if policy.poll() is not None:raise RuntimeError('Controller failed; no automatic retry')
                    try:
                        with socket.create_connection(('127.0.0.1',port),timeout=1):break
                    except OSError:pass
                    if time.monotonic()>startup:raise RuntimeError('Controller startup timeout')
                    time.sleep(2)
                cmd=[str(RBM/'.venv/bin/python'),'-u','-B',str(evaluator),'--scene-dir',spec['scene'],
                    '--env-id',spec['env_id'],'--seeds-json',spec['seeds_json'],'--validation-manifest',spec['manifest'],
                    '--output',str(case),'--mask-mode','oracle','--policy-port',str(port),
                    '--first',str(spec['seeds'].index(config['seed'])),'--count','1','--horizon',str(config['horizon']),
                    '--save-video','--video-size','512','--highres-grounding','--audit-targets','--audit-stride','1',
                    '--save-audit-masks','--verified-video-mode','--fail-fast']
                if group['item']=='nestle':cmd.append('--no-debug-seed')
                with (case/'eval.log').open('ab',buffering=0) as log:
                    simulation=subprocess.Popen(cmd,env=env,cwd=RBM,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                register(case,'eval',simulation,cmd);limit=time.monotonic()+3600
                while simulation.poll() is None:
                    check_stop()
                    if time.monotonic()>limit:raise RuntimeError('Simulation timeout, preserve partial evidence')
                    time.sleep(2)
                if simulation.returncode:raise RuntimeError('Infrastructure exception, do not count as policy failure')
                simulation=None;rows=complete_result_rows(case)
                if len(rows)!=1 or rows[0].get('status')=='exception' or rows[0]['seed']!=config['seed']:
                    raise RuntimeError('Result identity/completion mismatch')
                row=rows[0];metrics=case_metrics(case,row,config['chunk']);export_videos(case,row)
                summary=dict(group=key,**config,steps=row['steps'],environment_success=row['environment_success'],
                    full_success=designated_success(row),stage_only=row.get('verified_grasp_stage'),
                    terminal_reason=row['terminal_reason'],metrics=metrics)
                save(case/'diagnostic_summary.json',summary)
                owned_stop(policy);policy=None
                with mutex:
                    state['cases'][case_id]=summary;group['attempts']+=1
                    group['environment_successes']+=int(row['environment_success'])
                    group['full_successes']+=int(summary['full_success'])
                    if summary['full_success']:
                        group.update(status='success_case_found',found_case=case_id)
                    elif index+1<len(plans[key]):
                        group['status']='queued';jobs.put((key,index+1))
                    else:group['status']='preset_exhausted_no_success'
                    state['active'].pop(str(gpu),None);persist()
                jobs.task_done();time.sleep(2)
        except Exception as exc:
            stop.set()
            with mutex:state.setdefault('errors',{})[str(gpu)]=repr(exc);persist()
        finally:
            owned_stop(simulation);owned_stop(policy)
    persist()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(lane,gpu) for gpu in [0,1]]
        while not all(f.done() for f in futures):
            with mutex:
                for gpu,active in state['active'].items():
                    evidence=out/active['id']/f'seed_{active["seed"]:06d}_step_evidence.jsonl'
                    if evidence.exists():
                        rows=[json.loads(x) for x in evidence.read_text().splitlines(keepends=True) if x.endswith('\n') and x.strip()]
                        active['latest_step']=rows[-1]['step'] if rows else 0
                        active['stall_evidence']=stall_window(rows)
                persist()
            time.sleep(5)
        for f in futures:f.result()
    state['status']='blocked' if state.get('errors') else ('all_groups_have_success_case' if all(g['full_successes'] for g in groups.values()) else 'preset_exhausted')
    state['all_owned_children_exited']=True;state['active']={};persist();save(out/'results_summary.json',state)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        import sys,traceback
        traceback.print_exc()
        if '--plan' in sys.argv:
            out=Path(sys.argv[sys.argv.index('--plan')+1]).parent;p=out/'status.json'
            state=json.loads(p.read_text()) if p.exists() else {}
            state.update(status='blocked',error=repr(exc));save(p,state)
        raise
