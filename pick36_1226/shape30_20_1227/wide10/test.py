from plan import *
def rollout(tag,stage,assist,groups):
 cert={k:sha(X/k) for k in ['tray_worker.py','motion.py','eyes2.py','vision.py','plan.py','../servo3.py','../history9.py','../keypose9.py']+['probe01/cat%d.npz'%i for i in range(6)]}
 return runjob(tag,'live.py',groups,components=cert,stage=stage,recover=assist,
   upstream=sha(WB/'dex_net.py'),keypose=sha(D/'keypose9.py'),weights=sha(D/stage/'final.pt'),
   adapter=sha(D/'history9.py'),protocol=sha(D/'protocol_v3.json'))
if __name__=='__main__':
 jobs=build(81276)
 seen=[0,2,5,7,8,11,12,14,16,19,21,23,24,26,29,32,34,35]
 ids=[3*k+d for k,d in zip(seen,[0,1,2,0,1,2,1,2,0,2,0,1,2,0,1,2,1,0])]
 print([(i,jobs[i]['fault']) for i in ids])
 rollout(sys.argv[1],'tune',True,[[jobs[i] for i in ids]])
