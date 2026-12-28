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
# Decode quantity and affected ordinal separately; do not turn an order-level warning into a per-item action.
def choose(question,labels):
    msg=req['order']+'\n'+question+'只回答一个阿拉伯数字。'
    prefix=tok.apply_chat_template([{'role':'system','content':'提取订单信息。一罐=1，两罐=2，三罐=3。'}, {'role':'user','content':msg}],add_generation_prompt=True,tokenize=False)
    x=tok(prefix+('{"黑咖啡数量":' if '几罐？' in question else '{"倒下的罐序号":'),return_tensors='pt').input_ids
    with torch.inference_mode():
        scores=model(x).logits[0,-1,[tok.encode(c,add_special_tokens=False)[0] for c in labels]]
    return int(labels[int(scores.argmax())]),scores.tolist()
count,cscore=choose('黑咖啡要取几罐？','123')
ordinal,oscore=choose('倒下的是第几罐黑咖啡？首罐表示第1罐。','123')
print(count,ordinal,cscore,oscore,flush=True)
if count!=2 or ordinal!=1:
    raise ValueError('order disagreement')
plan=[]
for i,k in enumerate(['3-7-'+str(j+1) for j in range(count)]+[req['extra']]):
    plan.append(dict(slot=k,sku=catalog[k]['sku'],expected='down' if i+1==ordinal else 'upright',
                     steps=['base','lift','inspect','recover_if_down_else_depth_pick','basket','home']))
save('llm.json',dict(model='Qwen2.5-0.5B-Instruct',quantity=count,down=ordinal,quantity_logits=cscore,ordinal_logits=oscore))
save('plan.json',plan)
