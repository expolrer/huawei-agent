"""Read-only one-shot summary. No port, token, GUI or training writes."""
import json, time, collections, pathlib, statistics
D=pathlib.Path(__file__).resolve().parent
def get(p):return json.loads(p.read_bytes())
r=get(D/'live.json')
u=get(D.parent/'turn88_ppo2'/'parent.json')['updates']
def panel(model,n,kind):
 rows={}
 for part in range(2):
  p=D/f'{model}_u{n:06}_k{kind}_p{part}'/'done.json'
  if p.is_file():
   for a in get(p)['rows']:
    key=(a['sku'],a['seed'],a['kind'],a['angle_before'])
    assert key not in rows and a['mode']=='holdout'
    rows[key]=a
 return rows
def met(vals):
 vals=list(vals)
 return dict(n=len(vals),ok=sum(a['success'] for a in vals),grip=sum(a['grip'] for a in vals),
             reverse=sum(a['p_rev']>=.88 for a in vals),
             contact=sum(a['failure'] in ('neighbour','nonfinger','other_contact','self_contact','post_contact','force') for a in vals),
             fail=dict(collections.Counter(a['failure'] for a in vals if not a['success']).most_common()))
def pair(k):
 old=panel('turn88_ppo1',276,k);new=panel('turn88_ppo2',u+1,k)
 assert new.keys()<=old.keys() or len(old)<36
 both=old.keys()&new.keys()
 return dict(old=met(old.values()),new=met(new.values()),matched=len(both),
  gain=sorted(j[0] for j in both if not old[j]['success'] and new[j]['success']),
  loss=sorted(j[0] for j in both if old[j]['success'] and not new[j]['success']))
def full(n):
 hold={};cover=[[None]*5 for i in range(36)]
 for k in range(5,10):
  block=panel('turn88_ppo2',n,k)
  assert not hold.keys()&block.keys()
  hold.update(block)
 for a in hold.values():
  sku=a['sku'];kind=a['kind']
  assert cover[sku][kind] is None
  cover[sku][kind]='ok' if a['success'] else a['failure']
 return dict(step=n,cover=cover,overall=met(hold.values()),by_kind=[met(a for a in hold.values() if a['kind']==k) for k in range(5)])
ass=r.get('assessment') or {}
last=r.get('heldout') or {}
target=ass.get('target') if ass.get('state')=='validating' else last.get('step',u+1)
r['test']=full(target)
r['pair']={str(k):pair(k) for k in (3,5)}
r['read_at']=time.time()
r['parent']=u
r['curve']=[]
prev=''
for line in (D/'telemetry.jsonl').read_text().splitlines()[-160:]:
 try:m=json.loads(line)
 except ValueError:continue
 if m['snapshot']==prev or m['update']<=u:continue
 prev=m['snapshot']
 r['curve'].append([m['update']]+[m['recent'][k]['ok'] for k in ('control','diagonal','reverse')])
r['curve']=r['curve'][-20:]
r['window']=[]
if r['model']=='turn88_ppo2' and r['update']>u:
 run=D.parent/'turn88_ppo2'/'dual'
 st=get(run/'state.json')
 if st['updates']==r['update']:r['window']=st['reward_window']
for mode in ('fresh','baseline'):
 if r[mode]:r[mode].pop('by_product',None)
r.pop('probe',None)
if (D/'calibration_panel.json').exists():r['calibration']=get(D/'calibration_panel.json')
if (D/'release_parent.json').exists():
 start=get(D/'release_parent.json')['step']+1
 d=D.parent/'turn88_ppo2'/'dual';rows=[]
 first=max(start,r['update']-19)
 for step in range(first,r['update']+1):
  for f in get(d/f'report{step:06}.json')['folders']:
   rows.extend(get(d/f/'trials.json'))
 def slip(g):
  settled=[x for x in g if x['stand_s']]
  return dict(n=len(g),grip=sum(x['grip'] for x in g),ok=sum(x['success'] for x in g),negative=sum(x.get('escape',0)>.00001 for x in settled),
              settled=len(settled),median=round(statistics.median(x.get('slide_mm',0) for x in settled),2) if settled else None,
              touch=sum(x.get('brush',0)>0 for x in settled),
              align=sum(x['mirrored'] for x in g),fail=dict(collections.Counter(x['failure'] for x in g if x['failure']).most_common()))
 r['slip']=dict(first=first,start=start,last=r['update'],groups={k:slip([x for x in rows if x['init']==k]) for k in ('control','diagonal','reverse')})
if r['assessment'].get('state')=='validating' and (D/'assessment.log').exists():
 if time.time()-(D/'assessment.log').stat().st_mtime>1200:r['alerts'].append('validation_stale_20min')
if (D/'release.log').is_file() and 'Traceback' in (D/'release.log').read_text():r['alerts'].append('reward_switch_exception')
print(json.dumps(r,ensure_ascii=True,separators=(',',':')))