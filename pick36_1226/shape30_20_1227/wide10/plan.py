from launch import *
import numpy as np,random
def build(seed,pilot=False):
 rng=random.Random(seed)
 orders=[]
 for k in range(36):
  for b in range(3):
   batch_id=(seed-948001000)//1000
   turn=random.Random(853009+k*3+b)
   faults=['normal']*10
   pos=turn.sample(range(10),2)
   for u,j in enumerate(pos):faults[j]=['empty','slip','ood'][(2*b+u+k)%3]
   fault=faults[batch_id//3]
   dx=rng.uniform(-.018,.018);dy=rng.uniform(-.033,.033)
   if fault=='ood':dy=rng.choice([-1,1])*rng.uniform(.046,.057);dx=rng.uniform(-.025,-.018)
   if k%12==11:dy=abs(dy)
   if k%12==0:dy=-abs(dy)
   neighborhood=[v for v in range(36) if v//12==k//12 and 0<abs(v-k)<=4]
   rng.shuffle(neighborhood)
   swaps=[[neighborhood[0],neighborhood[1]]]
   if len(neighborhood)>=4 and rng.random()<.60:swaps.append(neighborhood[2:4])
   orders.append(dict(id=3*k+b,sku=k,depth=b,order=k,cohort='base9' if k in SEEN else 'novel27',level=k//12,
        dx=round(dx,6),dy=round(dy,6),swaps=swaps,seed=seed+3*k+b,fault=fault,probability=.2,replicate=1+batch_id//3,repeat=batch_id>=3,scale=3))
 return orders
if __name__=='__main__':
 if sys.argv[1]=='probe':
  g=[]
  jobs=build(6824400,True)
  for use in (False,True):
   for j in (2,1,0):
    for i in (0,18):
     g.append([jobs[k*3+j] if use else dict(sku=k,depth=j) for k in range(i,i+18)])
  runjob(sys.argv[2],'probe.py',g,eyes=sha(X/'eyes2.py'))
