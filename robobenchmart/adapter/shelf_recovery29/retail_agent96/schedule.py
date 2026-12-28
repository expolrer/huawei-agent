"""Order service. Its only external inputs are speech text and the static catalogue."""
import argparse, json, re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HOME=Path(__file__).resolve().parent
def compile_tasks(order, dest):
    dest.mkdir()
    db=json.loads((HOME/'inventory.json').read_bytes())
    by_name={e['label']:e['sku'] for e in db.values()}
    aliases={name:name for name in by_name}
    for name in by_name:
        if name.endswith(('瓶','罐')):
            aliases[name[:-1]]=name
        else:
            aliases[name+'瓶']=name
    # Catalogue lookup is independent of object state and order quantities.
    pattern='|'.join(map(re.escape,sorted(aliases,key=len,reverse=True)))
    matches=list(re.finditer(pattern,order))
    if not matches: raise ValueError('unknown SKU')
    names=list(dict.fromkeys(aliases[m[0]] for m in matches))
    choices={chr(65+i):name for i,name in enumerate(sorted(names))}
    system=('你是商超拣货调度员。根据订单输出商品编号和数量，使用阿拉伯数字，'
            '一=1，两=2，三=3。例如编号B两件和编号A一件，输出B:2,A:1。仅输出调度列表。商品编号：'
            +json.dumps(choices,ensure_ascii=False))
    messages=[{'role':'system','content':system},{'role':'user','content':order}]
    (dest/'input.json').write_text(json.dumps(messages,ensure_ascii=False,indent=2))
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(HOME/'qwen',local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(HOME/'qwen',torch_dtype=torch.float32,local_files_only=True).eval()
    prefix=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    raw=''
    def rank(candidates):
        x=tok(prefix+raw,return_tensors='pt').input_ids
        ids=[tok.encode(c,add_special_tokens=False) for c in candidates]
        assert all(len(c)==1 for c in ids)
        with torch.inference_mode():
            y=model(x).logits[0,-1,[c[0] for c in ids]]
        return candidates[int(y.argmax())]
    todo=list(choices)
    jobs=[]
    while todo:
        letter=rank(todo)
        todo.remove(letter)
        raw+=letter+':'
        count=rank('123')
        raw+=count+(',' if todo else '')
        sku=by_name[choices[letter]]
        available=sorted([k for k,x in db.items() if x['sku']==sku],key=lambda k:db[k]['row'])
        for slot in available[:int(count)]:
            jobs.append(dict(slot=slot,sku=sku,station=db[slot]['station'],
                        stages=['move_base','adjust_lift','observe','pick','basket','home'],
                        routes={'upright':'depth_pick','fallen':'recover_and_carry','unknown':'stop'}))
    print(raw,[(j['slot'],j['sku']) for j in jobs],flush=True)
    (dest/'decoded.txt').write_text(raw)
    # Independent quantity/identity guard. Never silently substitute a corrected plan.
    nums=dict(zip('一二两三123',[1,2,2,3,1,2,3]))
    expected=[]
    pos=0
    for m in matches:
        q=re.fullmatch(r'(?:我要|和|、)?([一二两三123])[罐瓶个件]?',order[pos:m.start()])
        if not q: raise ValueError('confirm quantity')
        expected.extend([by_name[aliases[m[0]]]]*nums[q[1]])
        pos=m.end()
    if pos!=len(order) or sorted(expected)!=sorted(j['sku'] for j in jobs):
        raise ValueError('order validation rejected model output')
    jobs.sort(key=lambda j:(expected.index(j['sku']),db[j['slot']]['row']))
    print('dispatch', [j['slot'] for j in jobs])
    (dest/'tasks.json').write_text(json.dumps(jobs,indent=2,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('order')
    p.add_argument('dest',type=Path)
    args=p.parse_args()
    compile_tasks(args.order,args.dest)
