"""A one-shot monotonic-clock gate and owner-checked deadline watchdog."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from force_training_agent import ROOT,environment,resource_gate,ticks,write


def under_root(path,base=ROOT):
    value=Path(path).resolve()
    if not value.is_relative_to(base.resolve()):raise ValueError('Path outside allowed workspace')
    return value


def owned_members(pgid,token):
    marker=('FORCE_OWNER_TOKEN='+token).encode()
    ours=[];others=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:
            pid=int(proc.name)
            if os.getpgid(pid)!=pgid:continue
            if (proc/'stat').read_text().split(')')[-1].strip().startswith('Z'):continue
            if marker in (proc/'environ').read_bytes().split(b'\0'):ours.append(pid)
            else:others.append(pid)
        except (OSError,ProcessLookupError):continue
    return ours,others


def cleanup(control,plan,sig,variant=None):
    path=control/'owned_training_groups.json'
    if not path.exists():return []
    registry=json.loads(path.read_text())
    if registry['owner_token']!=plan['owner_token']:raise ValueError('Wrong owner registry')
    events=[]
    for run in registry['runs']:
        if variant and run['variant']!=variant:continue
        ours,others=owned_members(run['pgid'],plan['owner_token'])
        if others:
            events.append(dict(refused=True,pgid=run['pgid'],unowned_members=others));continue
        if ours:
            try:os.killpg(run['pgid'],sig)
            except ProcessLookupError:continue
            events.append(dict(pgid=run['pgid'],signal=int(sig),verified_members=ours))
    return events


def validate_plan(plan):
    if Path(plan['root']).resolve()!=ROOT:raise ValueError('Wrong root')
    under_root(plan['control_dir'],ROOT/'control')
    for path in plan['outputs'].values():under_root(path,ROOT/'outputs')
    for spec in plan['initial_checkpoints'].values():under_root(spec['path'])
    if not plan['start_epoch']<plan['save_stop_epoch']<plan['end_epoch']:
        raise ValueError('Invalid training window')


def wait_until(due):
    while time.monotonic()<due:time.sleep(min(.5,max(0,due-time.monotonic())))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--watchdog',action='store_true');args=parser.parse_args()
    plan_path=under_root(args.plan,ROOT/'control')
    plan=json.loads(plan_path.read_text());validate_plan(plan)
    control=Path(plan['control_dir'])
    now=time.time()-plan['clock_offset_seconds']
    start=time.monotonic()+plan['start_epoch']-now
    end=time.monotonic()+plan['end_epoch']-now
    save=end-(plan['end_epoch']-plan['save_stop_epoch'])
    if args.watchdog:
        lock=(control/'watchdog.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        wait_until(save);(control/'STOP').touch()
        events=[]
        wait_until(end-10);events+=cleanup(control,plan,signal.SIGTERM)
        wait_until(end-.2);events+=cleanup(control,plan,signal.SIGKILL)
        write(control/'deadline_report.json',dict(window_closed=True,signals=events,
            client_time=time.time()-plan['clock_offset_seconds']))
        return
    lock=(ROOT/'control/training_global.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (control/'owned_training_groups.json').exists() or (control/'STOP').exists():
        raise RuntimeError('Existing registry or STOP: do not duplicate or resurrect a window')
    log=(control/'watchdog.log').open('a')
    env=environment();env['CUDA_VISIBLE_DEVICES']=''
    watch=subprocess.Popen(['.venv/bin/python','-u','-B','control/force_restart_agent.py',
        '--plan',str(plan_path),'--watchdog'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    state=dict(status='armed_waiting_0230',pid=os.getpid(),start_ticks=ticks(os.getpid()),
        watchdog_pid=watch.pid,watchdog_start_ticks=ticks(watch.pid),training_started=False,
        start_client_epoch=plan['start_epoch'],end_client_epoch=plan['end_epoch'])
    write(control/'status.json',state)
    wait_until(start)
    free,reason,inventory=resource_gate()
    if time.monotonic()>start+10:free,reason=False,'Missed exact start gate; no late start'
    if not (control/'cpu_preflight_passed.json').exists():free,reason=False,'CPU preflight missing'
    elif json.loads((control/'cpu_preflight_passed.json').read_text()).get('passed') is not True:
        free,reason=False,'CPU preflight failed'
    loader_check=control/'loader_preflight_passed.json'
    if not loader_check.exists() or json.loads(loader_check.read_text()).get('passed') is not True:
        free,reason=False,'Exact loader and optimizer CPU validation missing'
    for spec in plan['initial_checkpoints'].values():
        stat=Path(spec['path']).stat()
        if stat.st_size!=spec['bytes'] or stat.st_mtime_ns!=spec['mtime_ns']:
            free,reason=False,'Pinned initial checkpoint changed'
    for name,digest in plan['code_sha256'].items():
        if hashlib.sha256((ROOT/'control'/name).read_bytes()).hexdigest()!=digest:
            free,reason=False,'Frozen code changed: '+name
    state.update(resource_gate=reason,gate_time_client_epoch=time.time()-plan['clock_offset_seconds'])
    children=[];registry=dict(owner_token=plan['owner_token'],runs=[])
    if free:
        for output in plan['outputs'].values():
            if Path(output).exists() and any(Path(output).iterdir()):
                free,reason=False,'Output already contains a run'
        for port in plan['master_ports'].values():
            try:
                with socket.socket() as probe:probe.bind(('127.0.0.1',port))
            except OSError:free,reason=False,'DDP rendezvous port occupied'
    if free:
        try:
            for variant,devices in [('scratch',[4,5]),('warm',[6,7])]:
                for rank in range(2):
                    runenv=environment();runenv.update(CUDA_VISIBLE_DEVICES=','.join(inventory[g][0] for g in devices),
                        FORCE_OWNER_TOKEN=plan['owner_token'],RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='2',
                        MASTER_ADDR='127.0.0.1',MASTER_PORT=str(plan['master_ports'][variant]))
                    handle=(control/f'{variant}_rank{rank}.log').open('a')
                    child=subprocess.Popen(['.venv/bin/python','-u','-B','control/force_scheduled_train.py',
                        '--plan',str(plan_path),'--variant',variant],cwd=ROOT,env=runenv,
                        stdout=handle,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
                    handle.close()
                    run=dict(variant=variant,rank=rank,physical_gpu=devices[rank],pid=child.pid,
                        pgid=child.pid,start_ticks=ticks(child.pid),launched_at=time.time()-plan['clock_offset_seconds'])
                    registry['runs'].append(run);children.append((run,child))
                    write(control/'owned_training_groups.json',registry)
            state.update(status='training_starting',training_started=True,runs=registry['runs'])
        except BaseException:
            (control/'STOP').touch();cleanup(control,plan,signal.SIGTERM);raise
    else:state.update(status='start_gate_blocked_no_training_this_window',resource_gate=reason,skip_late_start=True)
    write(control/'status.json',state)
    names_checked=False
    while time.monotonic()<end:
        if children:
            exits={f"{run['variant']}_{run['rank']}":child.poll() for run,child in children}
            state['exit_codes']=exits
            for variant in ['scratch','warm']:
                codes=[code for key,code in exits.items() if key.startswith(variant+'_')]
                if any(code not in [None,0] for code in codes):
                    (control/(variant+'_STOP')).touch()
                    state.setdefault('variant_errors',{})[variant]=codes
            if not names_checked:
                rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True)
                names={int(row.split(',',1)[0]):row.split(',',1)[1].strip() for row in rows.splitlines() if row.split(',',1)[0].strip().isdigit()}
                observed={str(run['physical_gpu']):names[run['pid']] for run,child in children if run['pid'] in names}
                if len(observed)==4:
                    names_checked=True;state['nvidia_process_names']=observed
                    if set(observed.values())!={'.venv/bin/python'}:
                        (control/'STOP').touch();state['status']='process_name_validation_failed'
                    else:state['status']='training'
            state['progress']={}
            for variant,out in plan['outputs'].items():
                path=Path(out)/'progress.json'
                if path.exists():state['progress'][variant]=json.loads(path.read_text())
            if all(code==0 for code in exits.values()):state['status']='training_completed_or_saved'
        state['updated_at_client_epoch']=time.time()-plan['clock_offset_seconds']
        write(control/'status.json',state)
        time.sleep(min(5,max(0,end-time.monotonic())))
    watch.wait(timeout=15)
    for run,child in children:child.wait(timeout=15)
    remaining=[]
    for run,child in children:remaining+=owned_members(run['pgid'],plan['owner_token'])[0]
    state.update(window_closed=True,all_owned_training_processes_exited=not remaining,
        remaining_owned_pids=remaining,status='window_closed_training_saved' if children else 'window_closed_training_not_started',
        final_time_client_epoch=time.time()-plan['clock_offset_seconds'])
    write(control/'status.json',state)


if __name__=='__main__':main()
