"""Compile a simulation order against the measured station inventory."""
import json
import hashlib
from pathlib import Path
import random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

here = Path(__file__).resolve().parent
runs = here.parent
station = runs / 'align.4otWrxVl/work/aligned_stations.json'
assert hashlib.sha256(station.read_bytes()).hexdigest() == 'f8e392903d2ea995978654adc3da530a4b82c5607e8bb21d2b578ed245f44878'
cal = json.loads(station.read_bytes())
src = Path(cal['source_shelf']) / 'manifest.json'
assert hashlib.sha256(src.read_bytes()).hexdigest() == cal['shelf_sha256']
manifest = json.loads(src.read_bytes())
names = {r['sku']:r['label'] for r in json.loads((here/'clearances.json').read_bytes())}
catalog = {}
for row in manifest['placement_records']:
    l,c,d = (row[k] for k in ('level','column','row'))
    slot, = [q for q in cal['poses'] if (q['level'],q['column'])==(l,c)]
    profile = slot['profile']
    lo,hi = row['collision_min_m'],row['collision_max_m']
    center = [(x+y)/2 for x,y in zip(lo,hi)]
    center[1] += (d-1)*.003
    center[2] -= manifest['simulation_spawn_lift_m']
    catalog[f'{l}-{c}-{d}'] = dict(sku=row['sku'],label=names[row['sku']],actor=row['actor'],
        nominal_center_shelf_m=center,size_m=[y-x for x,y in zip(lo,hi)],level=l,column=c,row=d,
        station={k:profile[k] for k in ('base_world_xyz','base_world_quaternion_wxyz','lift_m','arm_rad','measured_jaw_m')})
assert len(catalog)==len(set(x['actor'] for x in catalog.values()))==108 and len(names)==36
def save(name,data):
    with (here/name).open('x') as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
if not (here/'inventory.json').exists():
    save('inventory.json',catalog)
assert catalog==json.loads((here/'inventory.json').read_bytes())
# Randomly select among the other 35 front facings. Never redraw after a failure.
if not (here/'request.json').exists():
    options=sorted(k for k,x in catalog.items() if x['row']==1 and x['sku']!='BlackCoffeeCan')
    extra=random.SystemRandom().choice(options)
    save('request.json',{'extra':extra,'order':'先取两罐黑咖啡，再取一件'+catalog[extra]['label']+'。首罐已倒下，扶正后直接放篮，不放回货架。'})
req=json.loads((here/'request.json').read_bytes())
ids=['3-7-1','3-7-2',req['extra']]
assert all(catalog[k]['sku']=='BlackCoffeeCan' for k in ids[:2])
torch.set_num_threads(4)
tok=AutoTokenizer.from_pretrained(here/'qwen',local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(here/'qwen',torch_dtype=torch.float32,local_files_only=True).eval()
# Constrained action ranking; each choice is checked against the inventory contract.
plan=[]
for i,k in enumerate(ids):
    choices=['正常直立商品，用传统视觉抓取','倒伏商品，调用扶正抓取']
    if i%2: choices.reverse()
    prompt=req['order']+'\n本步：'+['第一罐黑咖啡，已倒伏','第二罐黑咖啡，直立',catalog[k]['label']+'，直立'][i]+'。选择正确动作，A：'+choices[0]+'。B：'+choices[1]+'。只回答A或B。'
    x=tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,return_tensors='pt')
    with torch.inference_mode():
        scores=model(x).logits[0,-1,[tok.encode(c,add_special_tokens=False)[0] for c in 'AB']]
    action='recover' if choices[int(scores.argmax())].startswith('倒') else 'depth_pick'
    plan.append(dict(slot=k,sku=catalog[k]['sku'],action=action,steps=['base','lift','inspect',action,'basket','home'],
                     prompt=prompt,logits=scores.tolist()))
print([(x['slot'],x['sku'],x['action']) for x in plan],flush=True)
if [x['action'] for x in plan]!=['recover','depth_pick','depth_pick']:
    raise ValueError('order/skill disagreement: blocked before motion')
save('plan.json',plan)
