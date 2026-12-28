from common import *
def reserve():
 rows=archive()
 base=next(r['adj'] for r in rows if r['sku']==33)
 job=read(D/'plan.json')['job']
 groups=[]
 for g in range(2):
  samples=[]
  for j in range(18):
   uid=959000+18*g+j
   samples.append(dict(id=uid,sku=33,seed=2026900000+uid,adj=dict(base,z=.247 if (j//2+g)%2==0 else .248),scale=j%2+1,split='base9',variant=90+g))
  groups.append(samples)
 return dict(job,tag='neck',groups=groups)
