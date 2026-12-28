"""Read-only evidence audit for one order, not a substitute for inspecting the footage."""
from pathlib import Path
import json,sys,hashlib,itertools
import numpy as np
import cv2
def read(p):return json.loads(p.read_bytes())
def check(test,msg):
    if not test:raise ValueError(msg)
def verify(root):
    d=root/'episode'
    order=root/'order'
    plan=read(order/'tasks.json')
    slots=[x['slot'] for x in plan]
    check(slots==['3-7-1','3-7-2','4-8-1'],'schedule')
    check(read(order/'input.json')[-1]=={'role':'user','content':'我要两罐黑咖啡和一个梅酒瓶'},'utterance')
    check((order/'decoded.txt').read_text().strip()=='A:2,B:1','quantity')
    db=read(root.parent/'inventory.json')
    rows=read(d/'sim/row_gap3.json')
    check(len(db)==108 and rows['counts']==[36]*3 and len(rows['rows'])==108,'inventory')
    for item in db.values():
        r=rows['rows'][item['actor']]
        check(np.allclose(r['shift_mm'],[0,3*(item['row']-1),0],atol=.001,rtol=0),'shelf comparison geometry')
    ledger=[json.loads(x) for x in (d/'frames.jsonl').read_text().splitlines()]
    check([v[0] for v in ledger]==list(range(len(ledger))),'frame numbering')
    check([i for i,_ in itertools.groupby(r[1] for r in ledger)]==[0,1,2],'three consecutive items')
    moves=[(s,list(g))for s,g in itertools.groupby(read(d/'drive.json'),lambda r:r['stage'])]
    docks=[(j,g) for j,(s,g) in enumerate(moves) if s=='base']
    check(len(docks)==3,'three base approaches')
    result=[]
    for i,task in enumerate(plan):
        slot=db[task['slot']]
        check(slot['sku']==task['sku'] and slot['station']==task['station'],'catalogue link')
        station=slot['station']
        j,g=docks[i]
        phase,lift=moves[j+1]
        travel=np.linalg.norm(np.subtract(g[-1]['xy'],g[0]['xy']))
        error=np.linalg.norm(np.subtract(station['base_world_xyz'][:2],g[-1]['xy']))
        check(phase=='lift' and travel>.25 and error<.0004,'base')
        check(abs(lift[-1]['q'][3]-station['lift_m'])<.0003 and abs(lift[-1]['q'][3]-lift[0]['q'][3])>.04,'lift')
        states=[k for k,_ in itertools.groupby(r[2] for r in ledger if r[1]==i)]
        expected=['base','lift','recover' if i==0 else 'pick','carry','lower','open','settle','home']
        seq=iter(states)
        check(all(k in seq for k in expected),str(states))
        if i==0:
            decision=read(d/'decision.json')
            check(decision['skill']=='recover_and_carry' and all(v['decision']=='fallen' for v in decision['views'].values()),'visual routing')
            fit=read(d/'static_axis.json')['frames'][-1]['fit']
            check(abs(fit['upright'][2])<.1,'not initially fallen')
            h=read(d/'handoff.json')
            check(h['fit']['tilt_deg']<8 and h['held'] and len(h['motion'])>0 and all(t['held'] for t in h['motion']),'righting')
            check(h['release']['phase']=='verified','first release')
            tail=h['release']['samples'][-30:]
            check(all(not t['finger'] for t in tail),'finger contact')
            home=tail[-1]['joints'][4:11]
        else:
            path=d/('second' if i==1 else 'third')
            pick=read(path/'pick.json')
            score=pick['score']
            check(score['physical_grasp'] and score['held_clear'] and score['terminal_steps'] and all(
                t['held'] and t['clearance_m']>0 and not t['target_neighbor_contact'] for t in score['terminal_steps']),'held exit')
            samples=read(path/'placement.json')
            check(read(path/'verified.json')==samples[-1],'release receipt')
            check(all(t['held'] for t in samples if t['stage'] in ('carry','lower')),'lost payload')
            tail=samples[-30:]
            check(all(t['free'] for t in tail),'finger contact')
            home=tail[-1]['q'][4:11]
        err=max(abs(np.subtract(home,station['arm_rad'])))
        check(err<.005,'arm home')
        check(len(tail)==30 and all(not t['held'] for t in tail) and sum(t.get('support',t.get('supported'))for t in tail)>=25,'support')
        poses=np.array([t['pose'] for t in tail])
        movement=np.max(np.linalg.norm(poses[:,:3,3]-poses[-1,:3,3],axis=1))
        check(movement<.005 and np.min(poses[:,2,2])>.98,'settle')
        result.append(dict(slot=task['slot'],travel_m=travel,base_error_mm=error*1000,lift_m=lift[-1]['q'][3],home_error_rad=err,settle_mm=movement*1000))
    check(read(d/'completed.json')==slots,'episode completion')
    movie=d/'order_review.mp4'
    stream=cv2.VideoCapture(str(movie))
    check(stream.isOpened() and stream.get(5)==20 and stream.get(3)==1920 and stream.get(4)==960,'format')
    n=0
    while stream.grab():n+=1
    stream.release()
    check(n==len(ledger),'missing movie frames')
    with movie.open('rb') as f:
        digest=hashlib.sha256()
        for block in iter(lambda:f.read(2**20),b''):digest.update(block)
    return dict(rows=result,frames=n,sha256=digest.hexdigest())
if __name__=='__main__':print(json.dumps(verify(Path(sys.argv[1])),indent=2))
