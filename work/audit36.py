from pxr import Usd,UsdGeom as G,UsdPhysics as U,UsdUtils
from collections import Counter
from fluid108 import fluidshape
from pathlib import Path
import json,numpy as np
root=Path('portable').resolve()
ext=root/'yam108';stage=root/'hybrid/yam108.usda'
manifest=json.load(open(ext/'manifest.json'));cfg=json.load(open(ext/'params.json'))
s=Usd.Stage.Open(str(stage))
assert len(cfg)==36 and not s.GetCompositionErrors()
prims=list(s.GetPrimAtPath('/World/Stock').GetChildren())
assert len(prims)==len(manifest['items'])==108
assert set(Counter(x['sku'] for x in manifest['items']).values())=={3}
for i,o in enumerate(manifest['items']):
 p=s.GetPrimAtPath('/World/Stock/sku_%03d'%i)
 assert p.HasAPI(U.RigidBodyAPI) and abs(U.MassAPI(p).GetMassAttr().Get()-o['mass'])<1e-6
 assert o['shape_count']>0 and sum(int(t.HasAPI(U.CollisionAPI)) for t in Usd.PrimRange(p))==o['shape_count']
 assert s.GetPrimAtPath(str(p.GetPath())+'/Drink').IsValid()==o['dynamic_liquid']
 assert np.max(abs(np.array(p.GetAttribute('xformOp:translate').Get())-o['xyz']))<1e-6
layers,files,miss=UsdUtils.ComputeAllDependencies(str(stage))
deps=sorted({str(Path(t).resolve().relative_to(root)) for t in [l.realPath for l in layers]+list(files) if t})
assert all(Path(str(t)).name in ('OmniGlass.mdl','OmniPBR.mdl','OmniSurface.mdl') for t in miss),miss
assert all(k not in ' '.join(deps).lower() for k in ['nongfu','mizone','ganten','\u519c\u592b\u5c71\u6cc9','\u8109\u52a8','\u767e\u5c81\u5c71'])
errors={}
for k,par in cfg.items():
 if not par['dynamic']:continue
 errors[k]=[]
 for deg in [0,10,24,45,72,89,90,104,137,165,180]:
  a=np.deg2rad(deg)
  body,surface,rim,vol=fluidshape(par,np.array([np.sin(a),0.,np.cos(a)]))
  for m in [body,surface,rim]:assert np.isfinite(m[0]).all() and m[1].max()<len(m[0]) and m[1].min()>=0
  errors[k].append(abs(vol*1e6-par['nominal_ml'])/par['nominal_ml'])
result=dict(products=len(cfg),assets=len(deps),quantities=dict(Counter(v['category'] for v in cfg.values())),origins=dict(Counter(v['origin'] for v in cfg.values())),liquid_types=len(errors),orientation_samples=sum(len(t) for t in errors.values()),max_volume_relative_error=float(np.max(list(errors.values()))),max_per_sku={k:max(v) for k,v in errors.items()},collision_shapes=sum(o['shape_count'] for o in manifest['items']),dynamic_liquids=manifest['dynamic_liquids'])
print(str(result)[:460])
assert len(errors)==19 and result['max_volume_relative_error']<.002
Path('audit36.json').write_text(json.dumps(result,indent=2))
Path('yam_deps.json').write_text(json.dumps(deps,indent=1))

