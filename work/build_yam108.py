import numpy as np,json,sys,os
from pathlib import Path
from pxr import Usd,UsdGeom as G,UsdPhysics as U,UsdShade as H,Gf,Sdf,Vt
from fluid108 import meshset,update,surface
V=Sdf.ValueTypeNames
root=Path('portable')
ext=root/'yam108';params=json.load(open(ext/'catalog36.json'))
if '--refresh-yam' not in sys.argv:
 import runpy
 runpy.run_path('assemble36.py')
 sys.exit(0)
def paint(name,col,rough=.32,metal=0.,ior=0.,thin=True):
 m=H.Material.Define(s,'/Item/Optics/'+name)
 u=H.Shader.Define(s,str(m.GetPath())+'/Preview')
 u.CreateIdAttr('UsdPreviewSurface')
 def var(shader,k,t,value):shader.CreateInput(k,t).Set(value)
 var(u,'diffuseColor',V.Color3f,Gf.Vec3f(*col));var(u,'roughness',V.Float,rough);var(u,'metallic',V.Float,metal)
 m.CreateSurfaceOutput().ConnectToSource(u.CreateOutput('surface',V.Token))
 if ior:
  var(u,'opacity',V.Float,.24)
  d=H.Shader.Define(s,str(m.GetPath())+'/Glass')
  d.CreateImplementationSourceAttr(H.Tokens.sourceAsset);d.SetSourceAsset(Sdf.AssetPath('OmniGlass.mdl'),'mdl');d.SetSourceAssetSubIdentifier('OmniGlass','mdl')
  var(d,'glass_color',V.Color3f,Gf.Vec3f(*col));var(d,'glass_ior',V.Float,ior)
  var(d,'thin_walled',V.Bool,thin);var(d,'frosting_roughness',V.Float,rough);var(d,'depth',V.Float,.055)
  m.CreateSurfaceOutput('mdl').ConnectToSource(d.CreateOutput('out',V.Token))
 return m
def bind(m,ma):H.MaterialBindingAPI.Apply(m.GetPrim()).Bind(ma)
def mesh(name,ma=None):
 m=G.Mesh.Define(s,'/Item/'+name);m.CreateSubdivisionSchemeAttr('none')
 if ma:bind(m,ma)
 return m
def wrap(original,ma,low,high):
 f=np.asarray(original.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
 v=np.asarray(original.GetPointsAttr().Get(),float)[f]
 n=np.asarray(original.GetNormalsAttr().Get(),float).reshape(-1,3,3)
 st=np.asarray(G.PrimvarsAPI(original).GetPrimvar('st').ComputeFlattened(),float).reshape(-1,3,2)
 block=np.concatenate([v,n,st],axis=2)
 res=[]
 for p in block[(v[:,:,2].min(1)<=high)&(v[:,:,2].max(1)>=low)]:
  for z,sign in [(low,1),(high,-1)]:
   buf=[]
   for j,b in enumerate(p):
    a=p[j-1];ia=sign*(a[2]-z)>=0;ib=sign*(b[2]-z)>=0
    if ia!=ib:buf.append(a+(b-a)*((z-a[2])/(b[2]-a[2])))
    if ib:buf.append(b)
   p=buf
  for i in range(1,len(p)-1):res.extend([p[0],p[i],p[i+1]])
 x=np.array(res);x[:,:2]*=1.0045
 w=mesh('PrintedWrap',ma);meshset(w,x[:,:3],np.arange(len(x)).reshape(-1,3),x[:,3:6])
 w.CreateDoubleSidedAttr(True)
 pv=G.PrimvarsAPI(w).CreatePrimvar('st',V.TexCoord2fArray,'vertex')
 pv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(x[:,6:],dtype=np.float32)))
def solid(name,rings,mat=None,flute=False):
 m=mesh(name,mat);cnt=84 if flute else 32;t=np.arange(cnt)*2*np.pi/cnt
 v=np.concatenate([np.stack([np.cos(t)*r*(1+a*np.cos(21*t)),np.sin(t)*r*(1+a*np.cos(21*t)),np.full(cnt,z)],1) for z,r,a in rings])
 jj=np.arange(len(v)).reshape(-1,cnt);lo=jj[:-1];hi=jj[1:]
 f=surface(lo,np.roll(lo,-1,1),np.roll(hi,-1,1),hi)
 for row,back in ((jj[0],True),(jj[-1],False)):
  ff=np.stack([np.full(cnt-2,row[0]),row[1:-1],row[2:]],1);f=np.vstack([f,ff[:,::-1] if back else ff])
 meshset(m,v,f);return m
def contact(m,mat):
 m.MakeInvisible();p=m.GetPrim()
 U.CollisionAPI.Apply(p);U.MeshCollisionAPI.Apply(p).CreateApproximationAttr('convexHull')
 H.MaterialBindingAPI.Apply(p).Bind(mat,materialPurpose='physics')
for key,par in params.items():
 if par['origin']!='yam':continue
 from profiles108 import compute
 par.update(compute(key))
 dest=ext/(key+'.usdc')
 if dest.exists():s=Usd.Stage.Open(str(dest));s.GetRootLayer().Clear()
 else:s=Usd.Stage.CreateNew(str(dest))
 G.SetStageMetersPerUnit(s,1.);G.SetStageUpAxis(s,G.Tokens.z)
 p=G.Xform.Define(s,'/Item').GetPrim();s.SetDefaultPrim(p)
 p.GetReferences().AddReference('../'+par['source'])
 mm=U.MassAPI.Apply(p)
 mm.CreateMassAttr(par['mass']);mm.CreateCenterOfMassAttr(Gf.Vec3f(*par['com']))
 mm.CreateDiagonalInertiaAttr(Gf.Vec3f(*par['inertia']));mm.CreatePrincipalAxesAttr(Gf.Quatf(1,0,0,0))
 p.AddAppliedSchema('PhysxRigidBodyAPI')
 for k,v in [('linearDamping',.015),('angularDamping',.06)]:
  p.CreateAttribute('physxRigidBody:'+k,V.Float).Set(v)
 body=next(G.Mesh(c) for c in Usd.PrimRange(p) if c.IsA(G.Mesh) and not c.HasAPI(U.CollisionAPI))
 mat=next(H.MaterialBindingAPI(c).ComputeBoundMaterial('physics')[0] for c in Usd.PrimRange(p) if c.HasAPI(U.CollisionAPI))
 assert mat
 # YAM friction values are dry steel pair values. Use average combine against
 # a dedicated shelf material, without changing the robot or the floor.
 ma=U.MaterialAPI(mat.GetPrim())
 ma.CreateStaticFrictionAttr(2*par['friction_static']-.45)
 ma.CreateDynamicFrictionAttr(2*par['friction_dynamic']-.35)
 rad={'pellegrino':.03478,'sapporo':.026738,'heineken':.025477,'coke':.026237}[key]
 contact(solid('Foot',[(0,rad,0),(.002,rad,0)]),mat)
 h=par['h']
 if key!='coke':
  wrap(body,H.MaterialBindingAPI(body.GetPrim()).ComputeBoundMaterial()[0],*[x*.001 for x in par['band']])
  bind(body,paint('GlassWall',par['tint'],.022,ior=1.51))
  clear=key=='pellegrino'
  liq=paint('Liquid',(.86,.958,.98) if clear else (.83,.49,.11),.017,ior=1.333,thin=False)
  film=paint('AirWater',(.88,.985,1.) if clear else (.99,.81,.38),.025,ior=1.333)
  lip=paint('Edge',(.71,.89,.91) if clear else (.89,.69,.29),.12,.22)
  for name,ma in [('Drink',liq),('Interface',film),('Meniscus',lip)]:
   m=mesh(name,ma)
   if name!='Drink':m.CreateDoubleSidedAttr(True)
  update(s,'/Item',par,np.array([0.,0.,1.]))
  capcol={'pellegrino':(.028,.21,.107),'sapporo':(.62,.37,.086),'heineken':(.035,.28,.066)}[key]
  cap=paint('Crown',capcol,.25,.62)
  solid('SealedCap',[(h-.0058,.0153,.045),(h-.0053,.0156,.044),(h-.001,.0146,.018),(h+.0007,.0142,0),(h+.0013,.013,0)],cap,True)
  contact(solid('CapCollision',[(h-.005,.015,0),(h+.0013,.014,0)]),mat)
 cols=[c for c in Usd.PrimRange(p) if c.HasAPI(U.CollisionAPI)]
 for c in cols:
  c.AddAppliedSchema('PhysxCollisionAPI')
  for k,x in [('contactOffset',.0008),('restOffset',0.)]:c.CreateAttribute('physxCollision:'+k,V.Float).Set(x)
 assert not s.GetCompositionErrors()
 par['shapes']=len(cols)
 s.GetRootLayer().Save()
 print(key,len(cols),p.HasAPI(U.RigidBodyAPI),flush=True)
(ext/'catalog36.json').write_text(json.dumps(params,indent=1))
import runpy
runpy.run_path('assemble36.py')
