"""Predeclared full-shelf external disturbance fixtures. No recovery commands."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

# Lateral displacement in mm, lateral direction, inward component.
FIXTURES = ((0,1,.08), (-4,-1,.04), (4,1,.02), (-2,1,.06), (2,-1,.08))
CASES = ("YogurtDrinkBottle","AmberLagerBottle","TonicWaterCan")
CAN_CASES = ("GrapefruitSodaCan","BlackCoffeeCan","MilkCoffeeCan","CherrySodaCan")
MORE_CANS = ("GingerAleCan","GrapeSodaCan","ColaZeroCan","BerryEnergyCan",
             "WheatBeerCan","DryAppleCiderCan","LemonRadlerCan")
COUPLE_CASES = ("AmberLagerBottle","PearCiderBottle","SakeBottle")
CAN_COUPLE = MORE_CANS + CAN_CASES
COUPLE_GROUPS = (COUPLE_CASES, CAN_COUPLE)
COUPLE_SCALE = 1.60


def couple(rigid, frame, nominal, tick, *, direction, counter=False):
    """Passive simulation only. Opposed impulses at two heights."""
    if tick != 1:
        return None
    from bottle_inboard_recovery import disturb
    upper = disturb(rigid, frame, nominal, tick, direction=direction,
                    scale=1.2 if counter else COUPLE_SCALE, height_fraction=.84)
    lower = disturb(rigid, frame, nominal, tick, direction=tuple(-x for x in direction),
                    scale=1.7 if counter else COUPLE_SCALE, height_fraction=.22)
    return dict(upper, opposite=lower, fixture="counter_v1" if counter else "external_couple_v1")


def delayed(rigid,frame,nominal,tick,*,direction,outward=False,trim=False):
    """Passive perturbation only: same initial couple, then a fixed lateral pulse."""
    if tick==1:
        return couple(rigid,frame,nominal,tick,direction=direction)
    if tick!=3:
        return None
    import numpy as np
    from bottle_inboard_recovery import shoulder_impulse
    scale=1.6 if outward or trim else 1.
    _,speed=shoulder_impulse(nominal,(-direction[0],-.12 if trim else -.25 if outward else 0.),scale)
    impulse=float(rigid.get_mass())*speed
    point=rigid.entity.pose * rigid.cmass_local_pose
    rigid.add_force_at_point((frame[:3,:3]@impulse).astype(np.float32),point.p,mode="impulse")
    return dict(tick=tick,fixture="delayed_trim_v3" if trim else "delayed_out_v2" if outward else "delayed_com_v1",
                impulse_shelf_ns=impulse.tolist(),calibrated_speed_scale=scale,point="center_of_mass")


def run():
    here=Path(__file__).resolve().parent
    host,root,stations=sys.argv[1:4]
    counter=sys.argv[-1]=='--counter'
    outward=sys.argv[-1]=='--outpulse'
    trim=sys.argv[-1]=='--trimpulse'
    delay=trim or outward or sys.argv[-1]=='--delayed'
    cases=tuple(sys.argv[5:-1] if counter or delay else sys.argv[5:])
    if (counter or delay) and cases!=COUPLE_CASES:
        raise ValueError("counter only for three bottles")
    if host!="29" or sys.argv[4:5]!=["--cases"] or cases not in (CASES,CAN_CASES,MORE_CANS,*COUPLE_GROUPS) or here!=Path.cwd():
        raise ValueError("unexpected survey shard")
    receipt=dict(fixtures=FIXTURES,cases=cases,source="external_impulse",arm_commands=0,
                 bundle=hashlib.sha256((here/"source.sha256").read_bytes()).hexdigest())
    if trim:
        receipt.update(mode="delayed_trim_v3",scale=COUPLE_SCALE,heights=[.84,.22],pulse_tick=3,
                       pulse_scale=1.6,outward=.12)
    elif outward:
        receipt.update(mode="delayed_out_v2",scale=COUPLE_SCALE,heights=[.84,.22],pulse_tick=3,
                       pulse_scale=1.6,outward=.25)
    elif delay:
        receipt.update(mode="delayed_com_v1",scale=COUPLE_SCALE,heights=[.84,.22],pulse_tick=3,pulse_scale=1.)
    elif counter:
        receipt.update(mode="counter_v1",scale=[1.2,1.7],heights=[.84,.22])
    elif cases in COUPLE_GROUPS:
        receipt.update(mode="external_couple_v1", scale=COUPLE_SCALE, heights=[.84,.22])
    with (here/"protocol.json").open("x") as stream:
        json.dump(receipt,stream)
    for i in range(len(FIXTURES)):
        dest=here/f"fixture_{i}"
        dest.mkdir()
        with (dest/"trial.log").open("xb") as log:
            p=subprocess.run([sys.executable,"-Bu",here/"stock_contact_audit.py",host,root,stations,
                              "--cases",*cases,"--fixture-index",str(i),*([sys.argv[-1]] if counter or delay else [])],cwd=dest,stdout=log,
                             stderr=subprocess.STDOUT,timeout=1200)
        print(i,p.returncode,flush=True)
        p.check_returncode()


if __name__=="__main__":
    run()
