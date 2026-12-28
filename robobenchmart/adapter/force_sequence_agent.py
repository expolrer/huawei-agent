"""One fixed four-GPU window: finish Scratch, then train a new Fanta Warm."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from force_training_agent import ROOT, environment, resource_gate, ticks, write
from force_restart_agent import cleanup, owned_members, under_root, wait_until


def eligible_handoff(progress, exit_codes):
    return bool(exit_codes) and all(v==0 for v in exit_codes) and \
        int(progress.get('epoch',0))>=125 and int(progress.get('next_batch',-1))==0


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--watchdog',action='store_true');args=p.parse_args()
    path=under_root(args.plan,ROOT/'control');plan=json.loads(path.read_text())
    control=under_root(plan['control_dir'],ROOT/'control')
    if plan['root']!=str(ROOT):raise ValueError('Wrong root')
    if plan['allocation']!='scratch4_then_warm4':raise ValueError('Serial four-GPU allocation required')
    for out in plan['outputs'].values():under_root(out,ROOT/'outputs')
    for spec in plan['initial_checkpoints'].values():under_root(spec['path'])
    now=time.time()-plan['clock_offset_seconds']
    begin=time.monotonic()+plan['start_epoch']-now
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
    if any((control/name).exists() for name in ['owned_training_groups.json','STOP','agent_launch.json']):
        raise RuntimeError('Existing launch/registry/STOP; refuse duplicate window')
    env=environment();env['CUDA_VISIBLE_DEVICES']=''
    with (control/'watchdog.log').open('a') as handle:
        watch=subprocess.Popen(['.venv/bin/python','-u','-B','control/force_sequence_agent.py',
            '--plan',str(path),'--watchdog'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
            stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
    launch=dict(pid=os.getpid(),start_ticks=ticks(os.getpid()),watchdog_pid=watch.pid,
                watchdog_start_ticks=ticks(watch.pid),owner_token=plan['owner_token'])
    write(control/'agent_launch.json',launch)
    state=dict(status='armed_waiting_0230',training_started=False,**launch)
    write(control/'status.json',state)
    wait_until(begin)
    free,reason,inventory=resource_gate()
    if time.monotonic()>begin+10:free,reason=False,'Missed exact gate; never start late'
    check=control/'cpu_preflight_passed.json'
    if not check.exists() or json.loads(check.read_text()).get('passed') is not True:
        free,reason=False,'CPU preflight not passed'
    for index,uuid in plan['gpu_uuids'].items():
        if inventory.get(int(index),(None,))[0]!=uuid:free,reason=False,'GPU UUID changed'
    for spec in plan['initial_checkpoints'].values():
        stat=Path(spec['path']).stat()
        if stat.st_size!=spec['bytes'] or stat.st_mtime_ns!=spec['mtime_ns']:
            free,reason=False,'Pinned checkpoint changed'
    for name,digest in plan['code_sha256'].items():
        if hashlib.sha256((ROOT/'control'/name).read_bytes()).hexdigest()!=digest:
            free,reason=False,'Frozen source changed: '+name
    for out in plan['outputs'].values():
        if Path(out).exists() and any(Path(out).iterdir()):free,reason=False,'Output already contains a run'
    for port in plan['master_ports'].values():
        try:
            with socket.socket() as s:s.bind(('127.0.0.1',port))
        except OSError:free,reason=False,'DDP port occupied'
    registry=dict(owner_token=plan['owner_token'],runs=[])
    children={};phase=0
    def launch_group(variant,devices,source=None):
        nonlocal phase
        phase+=1;runs=[]
        for rank,device in enumerate(devices):
            env=environment();env.update(CUDA_VISIBLE_DEVICES=','.join(inventory[g][0] for g in devices),
                FORCE_OWNER_TOKEN=plan['owner_token'],RANK=str(rank),LOCAL_RANK=str(rank),
                WORLD_SIZE=str(len(devices)),MASTER_ADDR='127.0.0.1',
                MASTER_PORT=str(plan['master_ports'][variant]))
            cmd=['.venv/bin/python','-u','-B','control/force_flexible_train.py',
                 '--plan',str(path),'--variant',variant]
            if source:cmd+=['--resume-checkpoint',str(source)]
            with (control/f'{variant}_phase{phase}_rank{rank}.log').open('a') as h:
                child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=h,stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,start_new_session=True)
            run=dict(variant=variant,phase=phase,rank=rank,physical_gpu=device,pid=child.pid,
                     pgid=child.pid,start_ticks=ticks(child.pid))
            registry['runs'].append(run);runs.append((run,child))
            write(control/'owned_training_groups.json',registry)
        children[variant]=runs
    if free:
        launch_group('scratch',[4,5,6,7])
        state.update(status='training_starting',training_started=True)
    else:state.update(status='start_gate_blocked_no_training_this_window',resource_gate=reason,skip_late_start=True)
    state['gate_client_time']=time.time()-plan['clock_offset_seconds']
    switched=False
    while time.monotonic()<end:
        progress={}
        for variant,out in plan['outputs'].items():
            f=Path(out)/'progress.json'
            if f.exists():progress[variant]=json.loads(f.read_text())
        exits={v:[c.poll() for _,c in runs] for v,runs in children.items()}
        for variant,codes in exits.items():
            if any(c not in (None,0) for c in codes):
                (control/(variant+'_STOP')).touch()
                state.setdefault('variant_errors',{})[variant]=codes
        scratch_done=eligible_handoff(progress.get('scratch',{}),exits.get('scratch',[]))
        if scratch_done and not switched and time.monotonic()<save-120 and not (control/'STOP').exists():
            state['handoff']='waiting_for_all_owned_scratch_processes_to_exit_and_four_gpus_free'
            warm_codes=exits.get('warm',[])
            ready=not warm_codes or all(c==0 for c in warm_codes)
            if ready and not eligible_handoff(progress.get('warm',{}),warm_codes):
                remaining=[]
                for runs in children.values():
                    for run,_ in runs:
                        ours,others=owned_members(run['pgid'],plan['owner_token']);remaining+=ours+others
                if not remaining:
                    free4,why,new_inventory=resource_gate()
                    if free4:
                        inventory=new_inventory
                        source=Path(plan['outputs']['warm'])/'latest.ckpt' if warm_codes else None
                        if source:
                            pr=json.loads((source.parent/'progress.json').read_text())
                            if pr['next_batch']!=0:raise RuntimeError('Handoff must be at epoch boundary')
                        marker=control/'warm_RECONFIGURE'
                        if marker.exists():marker.rename(control/'warm_RECONFIGURE.fulfilled')
                        launch_group('warm',[4,5,6,7],source)
                        switched=True;state['handoff']='warm_running_four_gpus'
                    else:state['handoff']='blocked: '+why
            elif ready and eligible_handoff(progress.get('warm',{}),warm_codes):
                switched=True;state['handoff']='warm_already_completed_125_epochs'
        names={}
        try:
            rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True)
            names={int(a):b.strip() for a,b in [line.split(',',1) for line in rows.splitlines()] if a.strip().isdigit()}
        except (ValueError,subprocess.SubprocessError):pass
        observed={str(run['pid']):names[run['pid']] for runs in children.values() for run,c in runs if run['pid'] in names}
        if observed and any(name!='.venv/bin/python' for name in observed.values()):
            (control/'STOP').touch();state['status']='unexpected_process_name_stop_requested'
        elif observed:state['status']='training'
        elif children and all(c is not None for codes in exits.values() for c in codes):
            state['status']='all_current_training_groups_exited'
        state.update(progress=progress,exit_codes=exits,nvidia_process_names=observed,
                     updated_at_client_epoch=time.time()-plan['clock_offset_seconds'])
        write(control/'status.json',state)
        time.sleep(min(5,max(0,end-time.monotonic())))
    watch.wait(timeout=20)
    remaining=[]
    for run in registry['runs']:
        ours,_=owned_members(run['pgid'],plan['owner_token']);remaining+=ours
    state.update(status='window_closed',window_closed=True,remaining_owned_pids=remaining,
                 all_owned_training_processes_exited=not remaining)
    write(control/'status.json',state)


if __name__=='__main__':main()
