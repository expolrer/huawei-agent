"""Run isolated chunk experiments only after the protected main evaluation exits."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import time
import uuid

ROOT=Path(__file__).resolve().parent
DEX=Path.home()/'robot/dexgraspvla'
RBM=Path.home()/'robot/RoboBenchMart'
from evaluate_oracle_check10 import save,sha
from evaluate_selected_comparison import complete_result_rows,designated_success,export_videos


def same_process(record):
    p=Path('/proc')/str(record['pid'])
    try:return p.joinpath('stat').read_text().split(')')[-1].split()[19]==record['start_ticks']
    except OSError:return False


def gpu_apps():
    text=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name',
                                  '--format=csv,noheader'],text=True)
    return [x.strip() for x in text.splitlines() if x.strip()]


def verify_primary(primary,protocol):
    for variant in protocol['models']:
        for item,spec in protocol['items'].items():
            rows=complete_result_rows(primary/f'{variant}_{item}_oracle10')
            if len(rows)!=10 or {r['seed'] for r in rows}!=set(spec['seeds']):
                raise RuntimeError('Primary fixed-seed completion audit failed')
            if any(r.get('status')=='exception' for r in rows):
                raise RuntimeError('Primary infrastructure exception remains unresolved')


def summarize_trace(case,chunk,primary):
    import numpy as np
    from chunk_trace_metrics import delivered_error
    rows=complete_result_rows(case)
    if len(rows)!=1 or rows[0].get('status')=='exception':raise RuntimeError('Counterfactual case incomplete')
    row=rows[0];seed=row['seed']
    queries=[json.loads(x) for x in (case/'trace/queries.jsonl').read_text().splitlines() if x.strip()]
    blocks=[]
    for i,q in enumerate(queries):
        if q['query_index']!=i or q['control_step']!=i*chunk:raise ValueError('Query alignment mismatch')
        with np.load(q['trace_file'],allow_pickle=False) as data:blocks.append(data['action32'])
    with np.load(case/f'seed_{seed:06d}_oracle_actions.npz',allow_pickle=False) as data:actual=data['full_actions']
    error=delivered_error(blocks,actual,chunk)
    if error!=0:raise ValueError('Recorded prefixes differ from actually delivered actions')
    late=[q for q in queries if q['control_step']>=200]
    stage=row.get('stage_evidence') or {}
    after_lift=[q for q in queries if q['control_step']>=stage.get('confirmed_step',10**9)]
    reference=primary/'scratch_latest_stars_oracle10'/f'seed_{seed:06d}_oracle_actions.npz'
    with np.load(reference,allow_pickle=False) as data:old=data['full_actions']
    shared=min(len(actual),len(old))
    summary=dict(seed=seed,execution_chunk=chunk,steps=row['steps'],
        environment_success=row.get('environment_success'),designated_success=designated_success(row),
        lifted=row.get('verified_grasp_stage'),released=row.get('grounded_target_released'),
        queries=len(queries),actual_prefix_max_error=error,
        late_queries=len(late),late_tail_only_open_queries=sum(q['opening_only_in_unexecuted_tail'] for q in late),
        post_lift_queries=len(after_lift),post_lift_tail_only_open_queries=sum(q['opening_only_in_unexecuted_tail'] for q in after_lift),
        first_query_open_offset=queries[0]['first_open_offset'],last_query=queries[-1],
        first4_actions_vs_primary_max_error=float(np.abs(actual[:4,:8]-old[:4,:8]).max()),
        shared_actions_vs_primary_max_error=float(np.abs(actual[:shared,:8]-old[:shared,:8]).max()),
        full_prediction_blocks_saved=True,raw_policy_observations_saved=True,
        limitation='Chunk lengths change future states and query counts; do not infer causality from tail opening alone')
    save(case/'trace_summary.json',summary)
    return summary,row


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True);args=parser.parse_args()
    plan=json.loads(args.plan.read_text());out=args.plan.parent;primary=Path(plan['primary'])
    lock=(out/'agent.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    owner='chunk-counterfactual-'+uuid.uuid4().hex
    state=dict(status='waiting_for_primary_evaluation',owner_token=owner,cases={},gpu_used=False)
    def persist():save(out/'status.json',state)
    persist();start=time.monotonic()
    while True:
        if (out/'STOP').exists():state['status']='stopped_before_launch';persist();return
        current=json.loads((primary/'queue_status.json').read_text())
        if current['status']=='blocked':raise RuntimeError('Protected primary queue blocked; no diagnostics launched')
        if current['status']=='complete':
            if not any(same_process(p) for p in plan['protected_processes']):break
        elif not any(same_process(p) for p in plan['protected_processes']):
            raise RuntimeError('Protected queue process exited without completion')
        if time.monotonic()-start>48*3600:raise RuntimeError('Dependency wait expired without launching GPU work')
        state['last_primary_status']=current['status'];state['last_checked_at']=time.time();persist();time.sleep(30)
    if not current.get('all_owned_children_exited'):raise RuntimeError('Primary child cleanup not confirmed')
    protocol=json.loads((primary/'protocol.json').read_text())
    if sha(primary/'protocol.json')!=plan['primary_protocol_sha256']:raise RuntimeError('Primary protocol changed')
    verify_primary(primary,protocol)
    for p,digest in plan['source_sha256'].items():
        if sha(Path(p))!=digest:raise RuntimeError('Pinned implementation changed: '+p)
    model=protocol['models']['scratch_latest']
    if sha(Path(model['path']))!=model['sha256']:raise RuntimeError('Pinned controller changed')
    active=gpu_apps()
    if active:raise RuntimeError('Other GPU users present; no sharing or preemption: '+str(active))
    shared=(ROOT/'data/after_contact_collection.lock').open('a');fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source=primary/'eval_selected_oracle.py'
    if sha(source)!=protocol['evaluator_sha256']:raise RuntimeError('Primary evaluator changed')
    evaluator=out/'eval_counterfactual.py'
    if evaluator.exists():raise RuntimeError('Existing diagnostic evaluator; do not duplicate launch')
    evaluator.write_bytes(source.read_bytes())
    save(out/'diagnostic_protocol.json',dict(model=model,cases=plan['cases'],primary=str(primary),
        primary_protocol_sha256=plan['primary_protocol_sha256'],evaluator_sha256=sha(evaluator),
        source_sha256=plan['source_sha256'],mask_mode='oracle',physical_gpu=0,
        new_independent_results=True,primary_results_modified=False,official_score=False,
        rng='Unchanged production episode-seed plus query-index rule; not matched by physical timestep across chunk lengths',
        tracing='Original model sampling in bf16; retain all 32 steps before returning the requested prefix',
        raw_observations='Exact raw head RGB, wrist RGB, instance mask and 8D robot state for every query',
        no_policy_retry=True,success_based_seed_selection=False))
    state['status']='diagnostic_running';state['gpu_used']=True;persist()
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
         'XFORMERS_DISABLED':'1','PYTHONDONTWRITEBYTECODE':'1','FORCE_OWNER_TOKEN':owner,
         'PYTHONPATH':os.pathsep.join(map(str,[ROOT,DEX,DEX/'scripts']))}
    policy=simulation=None
    def stop_owned(child):
        if child is None or child.poll() is not None:return
        for p in Path('/proc').iterdir():
            if not p.name.isdigit():continue
            try:
                if os.getpgid(int(p.name))!=child.pid:continue
                environ=dict(x.split(b'=',1) for x in (p/'environ').read_bytes().split(b'\0') if b'=' in x)
                if environ.get(b'FORCE_OWNER_TOKEN',b'').decode()!=owner:
                    raise RuntimeError('Refusing to signal non-diagnostic process')
            except (FileNotFoundError,ProcessLookupError):pass
        os.killpg(child.pid,signal.SIGTERM)
        try:child.wait(timeout=30)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
    interrupted=False
    def interrupt(*_):
        nonlocal interrupted
        interrupted=True
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    try:
        spec=protocol['items']['stars']
        for index,config in enumerate(plan['cases']):
            if interrupted or (out/'STOP').exists():raise RuntimeError('Diagnostic stop requested')
            if shutil.disk_usage(out).free<8*1024**3:raise OSError('Insufficient disk reserve; preserve existing results')
            if gpu_apps():raise RuntimeError('New GPU owner detected between cases; do not share')
            case=out/config['id'];case.mkdir()
            state['active']=config;persist();port=19220+index
            with socket.socket() as probe:probe.bind(('127.0.0.1',port))
            cmd=[str(DEX/'venvs/dexgraspvla-full/bin/python'),'-u','-B',str(ROOT/'trace_oracle_chunk_server.py'),
                 '--checkpoint',model['path'],'--port',str(port),'--chunk',str(config['chunk']),'--trace',str(case/'trace')]
            with (case/'policy.log').open('ab',buffering=0) as log:
                policy=subprocess.Popen(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            save(case/'policy_launch.json',dict(pid=policy.pid,command=cmd,owner_token=owner))
            deadline=time.monotonic()+600
            while True:
                if policy.poll() is not None:raise RuntimeError('Diagnostic controller failed')
                try:
                    with socket.create_connection(('127.0.0.1',port),timeout=1):break
                except OSError:pass
                if interrupted or time.monotonic()>deadline:raise RuntimeError('Diagnostic controller startup interrupted/timed out')
                time.sleep(2)
            first=spec['seeds'].index(config['seed'])
            cmd=[str(RBM/'.venv/bin/python'),'-u','-B',str(evaluator),'--scene-dir',spec['scene'],
                 '--env-id',spec['env_id'],'--seeds-json',spec['seeds_json'],'--validation-manifest',spec['manifest'],
                 '--output',str(case),'--mask-mode','oracle','--policy-port',str(port),'--first',str(first),'--count','1',
                 '--horizon',str(config['horizon']),'--save-video','--video-size','512','--highres-grounding',
                 '--audit-targets','--audit-stride','1','--save-audit-masks','--verified-video-mode','--fail-fast']
            with (case/'eval.log').open('ab',buffering=0) as log:
                simulation=subprocess.Popen(cmd,env=env,cwd=RBM,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            save(case/'eval_launch.json',dict(pid=simulation.pid,command=cmd,owner_token=owner))
            deadline=time.monotonic()+3600
            while simulation.poll() is None:
                if interrupted or (out/'STOP').exists() or time.monotonic()>deadline:
                    raise RuntimeError('Diagnostic case interrupted/timed out')
                time.sleep(2)
            if simulation.returncode:raise RuntimeError('Diagnostic infrastructure failure; preserved, no retry')
            simulation=None
            summary,row=summarize_trace(case,config['chunk'],primary)
            if row['seed']!=config['seed']:raise RuntimeError('Counterfactual seed identity mismatch')
            export_videos(case,row)
            state['cases'][config['id']]=dict(**config,summary=summary);persist()
            stop_owned(policy);policy=None
            time.sleep(3)
        state['status']='complete';state['active']=None;state['all_diagnostic_children_exited']=True;persist()
        save(out/'results_summary.json',state)
    finally:
        stop_owned(simulation);stop_owned(policy)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        import sys,traceback
        print('CHUNK_DIAGNOSTIC_BLOCKED',repr(exc),flush=True);traceback.print_exc()
        if '--plan' in sys.argv:
            output=Path(sys.argv[sys.argv.index('--plan')+1]).parent
            save(output/'error.json',dict(status='blocked',error=repr(exc),primary_not_signaled=True,time=time.time()))
            status=json.loads((output/'status.json').read_text()) if (output/'status.json').exists() else {}
            status.update(status='blocked',error=repr(exc),primary_not_signaled=True)
            save(output/'status.json',status)
        raise
