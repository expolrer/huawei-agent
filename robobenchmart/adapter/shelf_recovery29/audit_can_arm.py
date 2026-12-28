"""Score short-can IK against logged geometry, never feed poses into IK."""
import numpy as np
import trimesh
from audit_can_reach import reach
from audit_can_pixels import archived_scene


def evaluate_arm(folder,assets,trial,fit,cloud,model,*,fine=False,transfer=False,setback=.022,shape_tilt=False,lift=False,rise_mm=30,opposite_band=False,diagnostic_band=None,margin=.002,roll=0.,long_neck=False,band_height=.075,neck_tilt=-8):
    edge_grid=long_neck in ('entry55','entry55.5') and band_height==.060 and setback==.025 and neck_tilt in (-4,-6)
    axial_grid=(long_neck in ('entry56','entry56.5') and band_height in (.060,.061,.062)
                and setback==.026 and neck_tilt in (-4,-6))
    axial_grid=axial_grid or (long_neck in ('entry56','entry56.5') and band_height==.060
                and setback in (.02525,.0255,.02575) and neck_tilt in (-4,-6))
    axial_grid=axial_grid or (trial['case']=='SakeBottle' and long_neck in ('entry56.75','entry57','entry57.25')
                and band_height==.060 and setback in (.02475,.025) and neck_tilt==-6)
    axial_grid=axial_grid or (trial['case']=='PearCiderBottle' and long_neck in ('entry56.25','entry56.5','entry56.75')
                and band_height==.060 and setback in (.0245,.02475) and neck_tilt==-6)
    axial_grid=axial_grid or (trial['case']=='PearCiderBottle' and long_neck in ('entry56.25','entry56.5')
                and band_height==.060 and setback in (.0225,.023,.02325) and neck_tilt==-6)
    # Offline pear contact-band comparison only, with the original 2 mm clearance.
    axial_grid=axial_grid or (trial['case']=='PearCiderBottle' and long_neck=='entry56.25'
                and band_height in (.075,.076,.077,.078,.079,.080,.081,.082,.083,.084,.090)
                and setback==.023 and neck_tilt==-6)
    axial_grid=axial_grid or (trial['case']=='SakeBottle' and long_neck in ('entry56.25','entry56.5')
                and band_height==.060 and setback in (.0235,.024,.0245,.025125,.025375,.025625) and neck_tilt==-5)
    axial_grid=axial_grid or (trial['case']=='SakeBottle' and long_neck in ('entry55.75','entry56')
                and band_height==.060 and setback in (.024875,.025,.025125) and neck_tilt==-5)
    edge_grid=edge_grid or axial_grid
    if neck_tilt!=-8 and not edge_grid and not (neck_tilt in (-4,-6,-10,-12) and long_neck in ('entry56','entry56.5')
                             and band_height in (.060,.065) and setback==.025):
        raise ValueError('outside wrist tilt diagnostic')
    grid=(long_neck in ('entry53','entry53.5','entry54','entry54.5') and
          band_height in (.060,.065) and setback in (.024,.025,.026))
    grid=grid or (long_neck in ('entry55','entry55.5','entry56','entry56.5') and
                  band_height in (.060,.065) and setback in (.024,.025))
    grid=grid or axial_grid
    if band_height!=.075 and not grid and not (long_neck=='entry54' and setback==.024 and band_height==.085):
        raise ValueError('unsupported contact band')
    aperture_test=(long_neck=='entry56' and band_height==.065 and setback==.025 and
                   neck_tilt==-8 and margin in (.001,.0015) and lift is False)
    if long_neck and not ((grid or long_neck is True or long_neck in ('entry55','entry54')) and fine and transfer and not opposite_band and not shape_tilt and
            diagnostic_band is None and (margin==.002 or aperture_test) and (grid or setback in ((.024,.025) if long_neck=='entry54' else (.022,))) and roll==0 and
            trial['case'] in ('AmberLagerBottle','PearCiderBottle','SakeBottle') and
            .23<=model.z[-1]<=.25 and .028<=np.interp(band_height,model.z,model.radius)<=.034):
        raise ValueError('unsupported long-neck screen')
    if roll and (diagnostic_band is None or not 0<abs(roll)<=6):
        raise ValueError('unsupported diagnostic roll')
    if not .001<=margin<=.002 or (margin!=.002 and diagnostic_band is None and not aperture_test):
        raise ValueError('opening changes require a diagnostic band')
    if diagnostic_band is not None and not (fine and transfer and not opposite_band):
        raise ValueError('diagnostic band requires offline transfer screen')
    if opposite_band and not (fine and transfer and shape_tilt and setback==.022):
        raise ValueError("unexpected opposite-band diagnostic")
    archive,scene=archived_scene(folder,assets,trial['neighbor_audit']['target'])
    arm=trimesh.collision.CollisionManager()
    for name,parts in archive['hand'].items():
        part,=parts
        arm.add_object(name,trimesh.convex.convex_hull(np.array(part)))
    assert len(archive['hand'])==10

    def score(fk,joints,q,path,jaw,raised=None):
        names=[j.find('child').get('link') for j in joints]
        adjacent={frozenset((j.find('parent').get('link'),j.find('child').get('link'))) for j in joints}
        adjacent.update(frozenset(('gripper_link',side+'_gripper_finger_link')) for side in ('l','r'))
        def check(nodes,obstacles=scene):
            closest=None
            hits=set()
            for i,(angles,opening) in enumerate(nodes):
                poses=[]
                palm=fk(angles,poses)
                for name,pose in zip(names,poses,strict=True):
                    arm.set_transform(name,pose)
                for side,sign in [('l',-1),('r',1)]:
                    t=palm.copy()
                    t[:3,3]+=sign*(.015425+opening)*palm[:3,1]
                    arm.set_transform(side+'_gripper_finger_link',t)
                dist,pair=arm.min_distance_other(obstacles,return_names=True)
                if not np.isfinite(dist):raise ValueError('invalid distance')
                row=(round(dist*1000,4),i,*pair)
                if closest is None or row<closest:closest=row
                if dist<=0:
                    hits.update(arm.in_collision_other(obstacles,return_names=True)[1])
                if fine:
                    hits.update(pair for pair in arm.in_collision_internal(return_names=True)[1]
                                if frozenset(pair) not in adjacent)
            return closest,sorted(hits)
        if raised is not None:
            # Offline rigid attachment only. Do not use archived poses for IK.
            _,other=archived_scene(folder,assets,trial['neighbor_audit']['target'])
            body=trimesh.collision.CollisionManager()
            for i,part in enumerate(archive['parts']):
                other.remove_object(f'target-{i}')
                body.add_object(str(i),trimesh.convex.convex_hull(np.asarray(part)))
            rel=np.linalg.solve(fk(raised[0]),np.array(archive['poses'][archive['target']]))
            gaps=[]
            for x in raised:
                for i in range(len(archive['parts'])):
                    body.set_transform(str(i),fk(x)@rel)
                gap,pair=body.min_distance_other(other,return_names=True)
                if not np.isfinite(gap):raise ValueError('invalid payload clearance')
                gaps.append((round(gap*1000,5),pair[1]))
            nodes=[x for a,b in zip(raised,raised[1:]) for x in np.linspace(a,b,5)]
            summary=dict(payload_start=gaps[0],payload_min_after_1mm=min(gaps[1:]),
                         payload_end=gaps[-1],arm=check(((x,opening_m-margin) for x in nodes),other))
            if lift in ("exit","center_exit","outward_exit"):
                from shelf_arm_frames import ARM_LINKS, ShelfArmFrames, cell_from_verified_shelf, exit_clearance
                shelf=assets.parent/'data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work'
                cell=cell_from_verified_shelf(shelf,np.array(trial['nominal_box_shelf_m']))
                end=fk(raised[-1])@rel
                rear=max(float(np.max(np.asarray(part)@end[1,:3]+end[1,3])) for part in archive['parts'])
                summary.update(exit_mm=round(1000*(cell.front-rear),3),withdraw_min=min(gaps[rise_mm:]),
                               worst_mm=gaps.index(min(gaps[1:])),rise_mm=rise_mm)
                assert tuple(names)==ARM_LINKS
                class Frames:
                    def poses(self,angles):
                        poses=[]
                        fk(angles,poses)
                        return np.stack(poses)
                frames=Frames()
                frames.cell=cell
                n=int(np.ceil(np.max(abs(path[0]-q))/.002))+1
                route=np.vstack([np.linspace(q,path[0],n),path[1:],raised[1:]])
                lane=ShelfArmFrames.audit(frames,q,route)
                summary['lane']=(lane['status'],lane['samples'],lane['worst'])
                links=dict(zip(names,frames.poses(raised[-1]),strict=True))
                for side,sign in [('l',-1),('r',1)]:
                    t=links['gripper_link'].copy()
                    t[:3,3]+=sign*(.015425+opening_m-margin)*t[:3,1]
                    links[side+'_gripper_finger_link']=t
                vertices={k:np.asarray(archive['hand'][k][0])@t[:3,:3].T+t[:3,3] for k,t in links.items()}
                out=exit_clearance(cell,vertices)
                summary['arm_exit']=(out['clear'],out['closest'],round(out['minimum_m']*1000,3))
            return summary
        n=int(np.ceil(np.max(abs(path[0]-q))/(.002 if fine else .01)))+1
        approach=check(zip(np.linspace(q,path[0],n),np.linspace(jaw,opening_m,n)))
        insert=check((x,opening_m) for a,b in zip(path,path[1:]) for x in np.linspace(a,b,21 if fine else 4))
        return approach,insert
    from audit_can_pads import compare_pads
    opening_m=.032
    if transfer:
        # Scale by the measured shape, not the actor ID. One fixed hypothesis per can.
        half=float(model.z[-1]/2)
        if half<=.035:
            return 'axial margin'
        off=-min(.026,max(0.,half-.038))
        tilt=0. if shape_tilt and half<.055 else -8.
        angle=65
        if opposite_band:
            off,tilt=-off,-8.
        if diagnostic_band is not None:
            angle,off,tilt=diagnostic_band
            if abs(off)>min(.026,max(0.,half-.038)) or not 45<=angle<=75 or abs(tilt)>16:
                raise ValueError('diagnostic band outside search bounds')
        if long_neck:
            off,tilt=band_height-half,neck_tilt
            angle=65 if long_neck is True else float(long_neck[5:])
        opening_m=float(np.interp(model.z[-1]/2+off,model.z,model.radius))+margin
        if not 0<opening_m<=.05:
            return 'aperture outside limits'
        try:
            pads=compare_pads(folder,fit,cloud,model,angle=angle,offset=off,tilt=tilt,setback=setback,roll=roll)[0]
        except ValueError as exc:
            return str(exc)
        return off,opening_m,pads,reach(folder,trial,fit,cloud,model,angle,off,reverse=True,tilt=tilt,score=score,setback=setback,lift=lift,rise_mm=rise_mm,roll=roll)
    grid=[(65,-.026,-8.),(65,-.028,-8.)] if fine else [
        (a,b,-8.) for a in range(62,67) for b in (-.024,-.026,-.028)]
    return [(angle,off,tilt,compare_pads(folder,fit,cloud,model,angle=angle,offset=off,tilt=tilt)[0],
             reach(folder,trial,fit,cloud,model,angle,off,reverse=True,tilt=tilt,score=score))
            for angle,off,tilt in grid]
