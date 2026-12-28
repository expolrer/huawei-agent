"""Offline lateral swept-box estimates. Not a motion or collision authorization."""
import hashlib
import json
from math import hypot, isfinite

SHELF_SHA = "9470c01771525874ca994d60d37cd8e15988850ee99cfa071309473aa28a3adb"


def extent(radius, height, fraction):
    # Center displacement = fraction * [r(1-cos t) + h/2 sin t].
    # Add the rotated half-width and maximize over the full quarter-turn.
    if not (isfinite(radius) and isfinite(height) and min(radius,height)>0 and 0<=fraction<=1):
        raise ValueError("invalid rolling box")
    return fraction*radius + hypot((1-fraction)*radius, (1+fraction)*height/2)


def screen(raw):
    if hashlib.sha256(raw).hexdigest()!=SHELF_SHA:
        raise ValueError("unexpected layout")
    m=json.loads(raw)
    lanes={}
    for p in m["placement_records"]:
        lanes.setdefault((p["level"],p["column"]),[]).append(p)
    if len(lanes)!=36 or any(sorted(i["row"] for i in lane)!=[1,2,3] for lane in lanes.values()):
        raise ValueError("incomplete stock")
    for (level,col), lane in sorted(lanes.items()):
        p=next(i for i in lane if i["row"]==1)
        lo,hi=p["collision_min_m"],p["collision_max_m"]
        x=(lo[0]+hi[0])*500
        r=(hi[0]-lo[0])*500
        h=(hi[2]-lo[2])*1000
        sides=[]
        for sign in (-1,1):
            other=lanes.get((level,col+sign))
            if other:
                space=min(sign*(1000*i["collision_min_m" if sign==1 else "collision_max_m"][0]-x)
                          for i in other)
            else:
                space=r+1000*m["minimum_lateral_deck_edge_clearance_m"]
            if not space>r:
                raise ValueError("invalid pitch")
            sides.append(space)
        yield dict(sku=p["sku"], level=level, column=col,
                   centered_mm=[round(s-extent(r,h,0),3) for s in sides],
                   pivot_mm=[round(s-extent(r,h,1),3) for s in sides])


if __name__=="__main__":
    from pathlib import Path
    import sys
    rows=list(screen(Path(sys.argv[1]).read_bytes()))
    for key in ("centered_mm","pivot_mm"):
        passing=[i["sku"] for i in rows if min(i[key])>0]
        print(key,len(passing),passing if len(passing)<18 else [i["sku"] for i in rows if i["sku"] not in passing])
    for row in rows:
        if row["sku"] in ("BlackCoffeeCan","LitEnergyDrinkClassic","TonicWaterCan","FantaSaborNaranja2L"):
            print(row)
