from pair import *
def done(tag):
 waitfor(X/(tag+'.verified'))
def expand():
 arms=['original','adapted']
 sets=[[scenes(i) for i in range(3)] for tag in arms]
 assert sets[0]==sets[1] and all({sets[0][i][k]['depth'] for i in range(3)}=={0,1,2} for k in range(36))
 assert len({j['seed'] for g in sets[0] for j in g})==108
 p=X/'paired108.json'
 if not p.exists():put(p,dict(groups=sets[0],hashes=read(X/'original.json')['hashes'],arms=arms))
 else:assert read(p)['groups']==sets[0]
 done('fixed_F')
 for t,stage in zip(arms,['base','tune']):
  done(t+'_R')
  for idx in (1,2):
   if stage=='base' and (D/'tune_data.json').exists():done('adapted_R')
   check(t+str(idx),idx,'R',stage)
   a=read(X/(t+str(idx)+'.json'))
   assert a['groups']==[sets[0][idx]] and a['hashes']==read(p)['hashes']
 print('PAIRED108_OK',time.ctime(),flush=True)
if __name__=='__main__':expand()
