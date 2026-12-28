"""Rebuild the original rack from 36 packaged product assets. No raw downloads required."""
import json,itertools
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom as G,UsdPhysics as U,Gf
root=Path('portable')
ext=root/'yam108';params=json.load(open(ext/'catalog36.json'))
s=Usd.Stage.Open(str(root/'hybrid/base.usda'))
s.RemovePrim('/World/Stock');G.Xform.Define(s,'/World/Stock')
slots=json.load(open('portable/hybrid/slots.json'))['items']
keys=list(params);items=[];boxes=[]
if 'order' in json.loads((ext/'layout36.json').read_text()):
 keys=json.loads((ext/'layout36.json').read_text())['order']
assert set(keys)==set(params)
assert len(keys)==36 and len(slots)==108
orient={0:-172,1:-173,2:-179,3:-174,4:-165,5:-175,6:-176,7:-181,11:-90,16:-168,17:-171,18:-77,19:-92,20:-82,21:-164,22:-173,26:-90,27:-90,31:-92,32:180}
for i,row in enumerate(slots):
 group=i//3;level=group//12;col=group%12;depth=i%3
 key=keys[group];par=params[key];par['yaw']=orient.get(group,par['yaw'])
 path='/World/Stock/sku_%03d'%i
 x=G.Xform.Define(s,path);p=x.GetPrim()
 p.GetReferences().AddReference('../yam108/'+key+'.usdc')
 assert p.HasAPI(U.RigidBodyAPI)
 par['shapes']=sum(int(c.HasAPI(U.CollisionAPI)) for c in Usd.PrimRange(p))
 w=par['width']*.5;h=par['h']+(.0013 if par['origin']=='yam' and par['dynamic'] else 0.)
 bounds=par.get('bounds',[[-w,-w,0],[w,w,h]])
 yaw=par['yaw'];a=np.deg2rad(yaw)
 q=[float(np.cos(a/2)),0.,0.,float(np.sin(a/2))]
 pts=np.array(list(itertools.product(*np.array(bounds).T)))@np.array([[np.cos(a),np.sin(a),0],[-np.sin(a),np.cos(a),0],[0,0,1]])
 spacing=np.ptp(pts[:,0])+.011
 pos=[max(.491,.429-pts[:,0].min())+depth*spacing,slots[group*3]['xyz'][1],[.182,.582,.982][level]]
 boxes.append([pts.min(0)+pos,pts.max(0)+pos])
 x.AddTranslateOp().Set(Gf.Vec3d(*pos));x.AddOrientOp().Set(Gf.Quatf(*q))
 items.append(dict(id=i,sku=key,group=group,previous_slot=row['sku'],level=level,col=col,depth=depth,xyz=pos,q=q,nominal_ml=par['nominal_ml'],mass=par['mass'],com=par['com'],inertia=par['inertia'],shape_count=par['shapes'],bounds=bounds,asset=par['asset'],category=par['category'],dynamic_liquid=par['dynamic']))
b=np.array(boxes);gap=np.max(np.maximum(b[:,None,0]-b[None,:,1],b[None,:,0]-b[:,None,1]),axis=2);np.fill_diagonal(gap,10)
assert gap.min()>.003 and b[:,:,0].min()>.419 and b[:,:,0].max()<.911
assert not s.GetCompositionErrors()
m=dict(items=items,sku_count=len(keys),min_clearance_mm=1000*gap.min(),dynamic_liquids=sum(x['dynamic_liquid'] for x in items))
(ext/'params.json').write_text(json.dumps(params,indent=1))
(ext/'manifest.json').write_text(json.dumps(m,indent=1))
s.GetRootLayer().Export(str(root/'hybrid/yam108.usda'))
print(len(items),len(keys),m['dynamic_liquids'],m['min_clearance_mm'],sum(r['mass'] for r in items))

