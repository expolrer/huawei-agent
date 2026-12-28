from verify2 import *
import sys
for f in sorted(D.glob('top??/top??_*/results.json')):
 dst=f.parent;sample=read(f)
 gate=dst/'partial_qc.json'
 if not gate.exists():
  bad=[];ok=0
  for x in check_folder(dst,sample['rows'],sample['sha']):
   if x['audit']:bad.append((x['sku'],x['scale'],x['audit']))
   else:ok+=1
  put(gate,dict(accepted=ok,bad=bad))
 a=read(gate)
 print(dst.name,a['accepted'],a['bad'],flush=True)
