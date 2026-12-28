from launch import *
import numpy as np,random
def build(seed,pilot=False):
 rng=random.Random(seed)
 orders=[]
 for k in range(36):
  for b in range(3):
   flag=rng.random()<.2
   fault=rng.choice(['empty','slip','ood']) if flag else 'normal'
   dx=rng.uniform(-.010,.010);dy=rng.uniform(-.023,.023)
   if fault=='ood':dy=rng.choice([-1,1])*rng.uniform(.033,.045);dx=rng.uniform(-.019,-.014)
   if k%12==11:dy=abs(dy)
   if k%12==0:dy=-abs(dy)
   neighborhood=[v for v in range(36) if v//12==k//12 and 0<abs(v-k)<=3]
   rng.shuffle(neighborhood)
   swaps=[[neighborhood[0],neighborhood[1]]]
   if len(neighborhood)>=4 and rng.random()<.60:swaps.append(neighborhood[2:4])
   orders.append(dict(id=3*k+b,sku=k,depth=b,order=k,cohort='base9' if k in SEEN else 'novel27',level=k//12,
        dx=round(dx,6),dy=round(dy,6),swaps=swaps,seed=seed+3*k+b,fault=fault,probability=.2,repeat=False,scale=3))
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
