from delivery import *
from verify30 import verify
def waitfor(p):
 while not p.is_file():
  proceed()
  time.sleep(8)
def check(tag,idx,letter,stage):
 waitfor(D/stage/'finished.json')
 if not (X/(tag+'_'+letter+'.verified')).is_file():
  run(tag,idx,letter,stage)
 verify(tag)
if __name__=='__main__':
 waitfor(X/'original_R.verified')
 verify('original')
 if not (D/'tune_data.json').is_file():check('fixed',0,'F','base')
 check('adapted',0,'R','tune')
 a,b=[read(X/(tag+'.json')) for tag in ['original','adapted']]
 assert a['groups']==b['groups'] and a['hashes']==b['hashes'] and a['scene']==b['scene']
 print('PAIR_OK',time.ctime(),flush=True)
