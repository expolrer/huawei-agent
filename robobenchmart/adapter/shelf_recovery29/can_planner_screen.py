"""Planner-only transfer of a camera-based grasp. Does not step the robot."""
import hashlib
import os
import json
import numpy as np
from full_shelf_visual_probe import matrix
from payload_geometry import support_only,visual_matrix
from recovery import Rejected
from shared_exit import SharedExitCheck
from shelf_arm_frames import ShelfArmFrames,cell_from_verified_shelf,require_arm_frames
from full_shelf_recipe_close96 import verify_preclose_pads
from can_visual_closure import predict


def scan(hold,shelf,target,before,settled,nominal,search,model,out,*,root,planner,coffee=None,calibration=None,tracked=None,berry=None,long_fixture=None):
    if long_fixture is not None:
        from long_planner_batch import CAL76,APPROACH76,reference
        open76=os.getenv('SIM_LONG_ENTRY') in APPROACH76
        stationary=(os.getenv('SIM_PEAR_APERTURE')=='1' and long_fixture==0
                    and out.name=='PearCiderBottle_tip' and calibration==[])
        if os.getenv('SIM_LONG_ENTRY') in CAL76:
            stationary=(long_fixture==0 and out.name=='PearCiderBottle_tip'
                        and calibration==[] and ((not open76 and tracked is None)
                             or (open76 and tracked==[] and os.getenv('SIM_LONG_OPEN76_SHA'))))
            if not stationary:
                raise Rejected('invalid 76 mm screen')
        if os.getenv('SIM_LONG_ENTRY')=='pearBand75':
            stage=os.getenv('SIM_PEAR75_STAGE')
            stationary=(long_fixture==0 and out.name=='PearCiderBottle_tip' and calibration==[]
                        and ((stage in ('stationary','slow','sweep') and tracked is None)
                             or (stage=='open' and tracked==[] and os.getenv('SIM_PEAR75_PROOF'))))
        slow_track=(os.getenv('SIM_PEAR_SLOW_OPEN')=='adf71c957b4725032f759d6a7ef9a6fcae31ee99a90ab4b3f95c495eebcb10da'
                    and os.getenv('SIM_PEAR_SLOW_SWEEP')=='9f701e84de744f5af8d4248820e2b1e28b32ba91039e4feb385a57258b18e857'
                    and not {'SIM_PEAR_OPEN','SIM_PEAR_SLOW','SIM_STATIONARY_SWEEP'} & os.environ.keys())
        standard_track=os.getenv('SIM_PEAR_OPEN')=='1' and 'SIM_PEAR_SLOW_OPEN' not in os.environ
        pear_track=(stationary and tracked==[] and (standard_track or slow_track)
                    and os.getenv('SIM_LONG_ENTRY')=='pear2300')
        if os.getenv('SIM_LONG_ENTRY')=='pearBand75':
            pear_track=stationary and stage=='open' and tracked==[]
        if open76:
            pear_track=stationary and tracked==[]
        if (coffee is not None or berry is not None or (tracked is not None and not pear_track)
                or (calibration is not None and not stationary)):
            raise Rejected('long fixture is a planner-only probe')
        t=reference(root/'audits/recovery_v02',out,long_fixture)
        case=t['case']
        if not np.allclose(search,t['search_box_shelf_m'],atol=1e-6,rtol=0):
            raise Rejected('changed long fixture search')
    elif berry is not None:
        if out.name!='BerryEnergyCan_tip':
            from shared_wall_batch import observe
            return observe(hold,shelf,target,before,settled,nominal,search,model,out)
        from berry_batch import reference,verify_frames
        t=reference(root/'audits/recovery_v02',berry)
        verify_frames(out,berry)
        case=t['case']
        if coffee is not None or not np.allclose(search,t['search_box_shelf_m'],atol=1e-6,rtol=0):
            raise Rejected('different berry region')
    elif coffee is not None:
        from coffee_reference import reference
        _,t=reference(root/"audits/recovery_v02/canPoses29.mjScBIzb",coffee)
        case=t["case"]
        if not np.allclose(search,t["search_box_shelf_m"],atol=1e-6,rtol=0):
            raise Rejected("different camera search region")
    else:
        case="TonicWaterCan"
        ref=root/"audits/recovery_v02/multiPose29.Y0Kjbs1o/fixture_0/vision/full_shelf_visual_readback.json"
        raw=ref.read_bytes()
        if hashlib.sha256(raw).hexdigest()!="81dcb75203c9a7444858205b915068707e7491c40e18b7dfe9262b0e8bed4553":
            raise Rejected("changed can reference")
        t,=[r for r in json.loads(raw)["trials"] if r["case"]==case]
    center=None
    digest=os.environ.get('SIM_TONIC_CENTER')
    if digest is not None:
        from tonic_center_review import review
        if (case!='TonicWaterCan' or any(x is not None for x in (coffee,berry,long_fixture))
                or (tracked is not None and (tracked!=[] or calibration!=[] or not os.getenv('SIM_CENTER_OPEN')))
                or (calibration is not None and not os.environ.get('SIM_TONIC_CENTER_PLAN'))
                or not np.allclose(search,t['search_box_shelf_m'],atol=1e-6,rtol=0)):
            raise Rejected('isolated tonic screen only')
        center=review(root/'audits/recovery_v02',out,digest)
    frame=matrix(shelf)
    if (out.name!=case+"_tip" or not np.allclose(np.linalg.inv(frame),t["shelf_from_world"],atol=1e-6,rtol=0)
            or not np.allclose(nominal,t["nominal_box_shelf_m"],atol=1e-6,rtol=0)):
        raise Rejected("different shelf frame")
    checker=SharedExitCheck(hold.env,target,frame,planner)
    published=root/"data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    checker.shelf_arm_frames=ShelfArmFrames(checker,cell_from_verified_shelf(published,nominal))
    start=checker.start[checker.indices]
    report=dict(status="screen_only",motion_authorized=False,arm_commands=0,closure_commands=0)

    def check(fit,q,path,palm,radius):
        entry=dict(status="rejected",pad_checks=[])
        pose=visual_matrix(fit)
        try:
            if not np.allclose(q,start,atol=.015,rtol=0):
                raise Rejected("arm outside standby bound")
            entry["support"]=checker.scene.contacts(pose)
            if not support_only(entry["support"]):
                raise Rejected("visual pose has non-support contacts")
            approach=np.linspace(start,path[0],1+int(np.ceil(max(abs(path[0]-start))/.002)))
            insertion=np.vstack([np.linspace(a,b,21)[1:] for a,b in zip(path,path[1:])])
            require_arm_frames(checker,start,np.vstack([approach,insertion]),entry)
            checker.virtual_start=checker.start.copy()
            checker.virtual_start[checker.jaws]=radius+.002
            entry["probes"]=checker.approach(pose,dict(arm_path=approach),dict(arm_path=insertion))
            terminal=checker.virtual_start.copy()
            terminal[checker.indices]=path[-1]
            pp=checker.pp
            pp.pinocchio_model.compute_forward_kinematics(terminal)
            actual=np.linalg.solve(checker.scene.plan_from_slot,
                pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix())
            entry["fk_delta_m"]=float(np.linalg.norm(actual[:3,3]-palm[:3,3]))
            if not (entry["fk_delta_m"]<=.0005 and np.max(abs(actual[:3,:3]-palm[:3,:3]))<=.001):
                raise Rejected("URDF and planner disagree")
            dense=center is not None or (long_fixture is not None and report.get('additional_grid_um')==10)
            verify_preclose_pads(checker,pose,terminal,radius,step_m=.00015,diagnostics=entry["pad_checks"],
                                 long_screen=dense)
            entry["status"]="approach_and_pads_screened"
            if calibration is not None:
                calibration.append((checker,pose.copy(),radius+.002,np.vstack([approach,insertion])))
                if tracked is not None:
                    tracked.append(fit)
        except Rejected as exc:
            entry["reason"]=str(exc)
        finally:
            checker.place(pose,checker.start)
        return entry

    try:
        if long_fixture is not None:
            from long_visual_probe import observation
            from audit_can_reach import reach
            fit,cloud,profile=observation(out,root/'shelf_recovery_assets_v01',case,t['station'],
                                          np.linalg.inv(frame),nominal,search)
            from long_planner_batch import band,entry_settings
            height=band()
            angle,tilt,setback=entry_settings(case)
            transition=case=='SakeBottle' and tilt==-5 and angle in (55.75,56)
            if transition or angle in (56,56.25,56.5):
                report.update(entry_deg=angle,tilt_deg=tilt,setback_m=setback)
            if transition or angle in (56.25,56.5):
                report['additional_grid_um']=10
            report['band_m']=height
            radius=float(np.interp(height,profile.z,profile.radius))
            if not .028<=radius<=.034 or not .23<=profile.z[-1]<=.25:
                raise Rejected('long profile out of range')
            def score(fk,joints,q,path,jaw):
                return check(fit,q,path,fk(path[-1]),radius)
            trial=dict(case=case,station=t['station'],shelf_from_world=np.linalg.inv(frame))
            report['routes']=reach(out,trial,fit,cloud,profile,angle,height-profile.z[-1]/2,
                                  reverse=True,tilt=tilt,setback=setback,score=score)
            return report
        if center is not None:
            report['tonic_center']=center
        report["routes"]=predict(out,root/"shelf_recovery_assets_v01",case,t["station"],
            np.linalg.inv(frame),nominal,search,planner_screen=check,bridge=berry is not None,
            opposite=berry is not None,center=center)
    except Rejected as exc:
        report.update(status="rejected",reason=str(exc))
    return report
