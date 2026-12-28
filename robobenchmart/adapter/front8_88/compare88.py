import csv,sys,json,hashlib,numpy as np
from pathlib import Path
from collections import Counter
base=Path('bottomC')
new=Path('liftD')
assert (new/'finished').exists()
src=np.load('episode-000-agl3qvy9/ep_000.npz')
ref=np.load(new/'00/movie.npz')['action']
assert np.array_equal(src['action'][:209],ref[:209]) and np.array_equal(src['action'][259:266],ref[259:])
assert np.array_equal(src['action'][:266,7],ref[:,7])
assert hashlib.sha256(ref[86:265].tobytes()).hexdigest()=='9083357a5140bcd23d335b06dcd7994d9eb9d341e035856d5accce80da289aa3'
links=json.loads((new/'00/start.json').read_bytes())['links']
stats=Counter()
rows=[]
for i,r in enumerate(json.loads((new/'grid.json').read_bytes())):
    assert r['id']==i
    name=f'{i:02}'
    p=new/name
    with np.load(p/'movie.npz') as m:
        n=len(m['action'])
        assert np.array_equal(m['action'],ref[:n])
        assert n==len(m['wrist_rgb'])==len(m['head_rgb'])
        held=bool(len(m['held'])>=209 and m['held'][203:209].all())
        ok=(p/'pass.json').exists()
        assert r['passed']==ok
        before=(base/name/'pass.json').exists()
        error=clear=deviation=''
        reason=''
        if ok:
            d=json.loads((p/'pass.json').read_bytes())
            assert d==json.loads((p/'measured.json').read_bytes())
            l=json.loads((p/'start.json').read_bytes())['links']
            deviation=max(np.linalg.norm(np.array(l[k])[:3,3]-np.array(links[k])[:3,3])*1000 for k in links)
            error=np.rad2deg(abs(m['state'][[86,265],:7]-src['state'][[86,265],:7])).max()
            clear=m['clearance'][-6:].min()*1000
            assert held and n==266 and error<=.5 and deviation<=1 and m['held'][209:].all() and clear>=17 and d['offset']<=.1
        else:
            reason=(new/(name+'.log')).read_text().split('collect_depth_grasp_pilot.Rejected:')[-1].strip()[-350:]
        rows.append([r['level'],r['column'],r['sku'],int(before),int(held),int(ok),n,error,clear,deviation,reason])
        stats.update(dict(total=1,baseline=int(before),held=int(held),passed=int(ok),gain=int(ok and not before),loss=int(before and not ok)))
assert len(rows)==len({r[2] for r in rows})==36
with open(new/'comparison.csv','x',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f)
    writer.writerow('层 列 名称 原通过 新夹持 新通过 帧数 起止最大偏差度 最小退出净空毫米 起点连杆偏差毫米 未通过原因'.split())
    writer.writerows(rows)
print(stats,[r[2] for r in rows if not r[5]])
