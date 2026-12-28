"""Auxiliary depth-to-action-keypoints regression fitted solely to accepted demonstrations."""
from pathlib import Path
import numpy as np, torch, sys
from collections import defaultdict
from path96 import fk,BASE_X,DY

def signature(frame):
    z,mask=frame[:2]
    y,x=np.where((mask>0)&(z>0))
    if not len(y):return np.zeros(23)
    # Fixed head extrinsics relative to the arm station. Optical depth in mm.
    xyz=np.c_[x-95.5,71.5-y,np.full(len(x),-136.96)]*(z[y,x,None]/136.96)
    R=np.array([[.681206,.438628,-.586143],[-.732092,.408140,-.545402],[0,.800641,.599144]])
    pts=xyz@R.T+[89.41,-322.5,430.28]
    a,b,c=pts.T
    height=max(10.,np.quantile(c,.999))
    def limits(t):return np.quantile(t,[.005,.995])
    x0,x1=limits(a);y0,y1=limits(b)
    ans=[height/22,(x1-x0)/17,(y1-y0)/17,(a.mean()-490)/15,b.mean()/15,np.log(len(c))/.5,
         (x0-455)/8,(x1-520)/9,y0/7,y1/8,c.mean()/20]
    for low,high in ((0,.23),(.23,.48),(.48,.7),(.7,1.01)):
        sl=(c>=height*low)&(c<height*high)
        if sl.sum()<5:sl=np.ones_like(c,bool)
        ans.extend([np.ptp(b[sl])/26,np.median(b[sl])/18,(np.median(a[sl])-470)/26])
    return np.array(ans)
def kernel(a,b):
    d=((a[:,None]-b[None])**2).sum(-1)
    return np.exp(-d/(2*3.2**2))+.35*np.exp(-d/(2*12.**2))
def predict(ck,frames):
    x=np.stack([signature(v) for v in frames])
    value=np.tile(ck['bias'].numpy()[None,:],(len(x),1))
    for layer in ck['layers']:
        value=value+kernel(x,layer['basis'].numpy())@layer['beta'].numpy()
    return value.reshape(len(x),7,8)
def fit_geom(rows,old=None):
    # Add a regularized residual update for adaptation, leaving the original mapping intact.
    from common import sha,pause
    by=defaultdict(list)
    for r in rows:by[r['origin']].append(r)
    xx=[];yy=[]
    for key,selected in by.items():
        pause()
        d=Path(key)
        assert sha(d/'motion.npz')==selected[0]['digest']
        with np.load(d/'motion.npz') as m:
            imgs=m['obs'][0].copy(); a=m['action']
            L=m['labels']
            idx=[np.nonzero(L==k)[0][-1] for k in ('prepare','approach','align','reach','grip','extract','clear')]
            for r in selected:
                e=r['env']
                assert m['seed'][e]==r['seed'] and r['ok']
                xx.append(imgs[e]);yy.append(a[idx,e].reshape(-1))
    x=np.stack([signature(v) for v in xx]);y=np.array(yy)
    if old is None:old=dict(bias=torch.from_numpy(y.mean(0)),layers=[])
    res=y-predict(old,xx).reshape(y.shape)
    beta=np.linalg.solve(kernel(x,x)+.045*np.eye(len(y)),res)
    return dict(bias=old['bias'],layers=old['layers']+[dict(basis=torch.from_numpy(x),beta=torch.from_numpy(beta))])
def pilot_ck():
    from common import D,archive,SEEN
    rows=[r for r in archive() if r['sku'] in SEEN]
    model=fit_geom(rows)
    torch.save(model,D/'geom_check.pt')
    print('CALIBRATION',len(rows))
def test_ck():
    from common import D
    model=torch.load(D/'geom_check.pt',weights_only=True,map_location='cpu')
    m=np.load(D/'pilot_sim/trial_000/motion.npz')
    p=predict(model,m['obs'][0])
    for j,(q,off,k) in enumerate(zip(p,m['offsets'],m['sku'])):
        xyz=fk(q[3,:7])[:3,3]+[BASE_X,-DY,-.18]-np.r_[off,0]
        print(k,(1000*np.r_[xyz,q[3,7],q[4,7]]).round(1))
if __name__=='__main__':
    if 'fit' in sys.argv:pilot_ck()
    test_ck()
