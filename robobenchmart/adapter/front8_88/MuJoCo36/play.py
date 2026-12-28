"""Kinematics with fixed merchandise. Use --check or --id 0..35 [--source bottomC|liftD|reference]."""
from pathlib import Path
import numpy as np, mujoco as mj, time, argparse, csv
here=Path(__file__).resolve().parent
ref=np.load(here/'reference.npz')
model=mj.MjModel.from_xml_path(str(here/'shelf.xml'))
d=mj.MjData(model)
base=model.body('torso_lift_link').id
ids=[model.body(n+'_link').id for n in 'shoulder_pan shoulder_lift upperarm_roll elbow_flex forearm_roll wrist_flex wrist_roll gripper'.split()]
def start(i,source):
    track=ref if source=='reference' else np.load(here/'plays'/('%s_%02d.npz'%(source,i)))
    model.body_pos[base]=ref['feet'][i]+(ref['mount'] if source=='reference' else track['mount'])[:3,3]
    mj.mj_resetData(model,d)
    return track['state']
def frame(q):
    d.qpos[:7]=q[:7]
    d.qpos[7:]=q[7]
    mj.mj_forward(model,d)
def check():
    rows=[]
    for i,key in enumerate(ref['sku']):
        seq=start(i,'reference')
        assert len(seq)==317
        peak=0.
        deck,others=[],[]
        for t,q in enumerate(seq):
            frame(q)
            e=np.linalg.norm(d.xpos[ids]-ref['feet'][i]-ref['refpos'][t],axis=1)
            peak=max(peak,e.max()*1000)
            for co in d.contact:
                if co.dist>=0:continue
                a,b=[model.geom(k).name for k in co.geom]
                if b.startswith('arm_'):a,b=b,a
                if not a.startswith('arm_'):continue
                if b.startswith('deck_'):deck.append((t,a,b,-1000*co.dist))
                if b.startswith('sku_') and not b.startswith('sku_%02d_0_'%i):others.append((t,a,b,-1000*co.dist))
        assert peak<1e-5
        rows.append([key,len(seq),peak,deck[0][0] if deck else '',max([x[3] for x in deck],default=0),others[0][0] if others else '',max([x[3] for x in others],default=0)])
    with (here/'kinematic_check.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['sku','frames','peak_fk_mm','first_deck_frame','max_deck_depth_mm','first_other_frame','max_other_depth_mm'])
        w.writerows(rows)
    print('stations',len(rows),'frames',sum(r[1] for r in rows),'peak_mm',max(r[2] for r in rows),'deck',sum(bool(r[4]) for r in rows),'other',sum(bool(r[6]) for r in rows))
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--check',action='store_true')
    a.add_argument('--id',type=int,choices=range(36),default=0)
    a.add_argument('--source',choices=['reference','bottomC','liftD'],default='reference')
    opt=a.parse_args()
    if opt.check:check()
    else:
        import mujoco.viewer
        seq=start(opt.id,opt.source)
        print(ref['sku'][opt.id],opt.source,len(seq),'frames. Kinematics only. Stock is static.')
        frame(seq[0])
        with mujoco.viewer.launch_passive(model,d) as viewer:
            viewer.cam.lookat[:]=ref['feet'][opt.id]+[0,-.29,.14]
            viewer.cam.azimuth=125
            viewer.cam.elevation=-19
            viewer.cam.distance=2.0
            while viewer.is_running():
                for q in seq:
                    if not viewer.is_running():break
                    with viewer.lock():frame(q)
                    viewer.sync()
                    time.sleep(.05)
                time.sleep(.55)
