"""Offline longitudinal clearance diagnostic, using only catalog and layout data."""
import json
from math import radians, sin, cos, isfinite
from pathlib import Path


def gap_mm(height, radii, pitch, degrees, dz=0.):
    """Front leans toward rear. Intersect linear profile segments at common heights."""
    if (len(radii)<2 or not all(isfinite(x) and x>0 for x in (height,pitch,*radii))
            or not 0<=degrees<=8 or not isfinite(dz)):
        raise ValueError("invalid shelf profile")
    a=radians(degrees)
    c,s=cos(a),sin(a)
    step=height/(len(radii)-1)
    gaps=[]
    # Even nonmonotone shoulder segments attain extrema at endpoints or rear knots.
    for i,(r0,r1) in enumerate(zip(radii,radii[1:])):
        y0,z0=i*step*s+r0*c,i*step*c-r0*s+dz
        y1,z1=(i+1)*step*s+r1*c,(i+1)*step*c-r1*s+dz
        for y,z in ((y0,z0),(y1,z1)):
            if 0<=z<=height:
                j=min(int(z/step),len(radii)-2)
                rear=radii[j]+(z/step-j)*(radii[j+1]-radii[j])
                gaps.append(pitch-rear-y)
        if z1!=z0:
            for j,r in enumerate(radii):
                t=(j*step-z0)/(z1-z0)
                if 0<t<1:
                    gaps.append(pitch-r-y0-t*(y1-y0))
    if not gaps:
        raise ValueError("profiles do not overlap vertically")
    return min(gaps)


def compare(layout,profiles):
    if len(layout["rows"])!=108 or len(profiles)!=36 or len({p["sku"] for p in profiles})!=36:
        raise ValueError("expected 36 unique columns")
    for item in profiles:
        sku=item["sku"]
        rows=sorted((int(k.rsplit(":",1)[1]),v["center_margin_mm"][1])
                    for k,v in layout["rows"].items() if k.split(":")[0].split(".")[-1]==sku)
        if [i for i,_ in rows]!=[0,1,2] or not rows[0][1]<rows[1][1]<rows[2][1]:
            raise ValueError(sku)
        pitch=rows[1][1]-rows[0][1]
        yield dict(sku=sku,pitch_mm=pitch,gap_mm={str(d):gap_mm(item["height"],item["rad"],pitch,d)
                                                  for d in (0,.25,.5,1,5)})


if __name__=="__main__":
    import sys
    layout,profiles=(json.loads(Path(p).read_bytes()) for p in sys.argv[1:])
    data=list(compare(layout,profiles))
    for d in data[0]["gap_mm"]:
        values=[row["gap_mm"][d] for row in data]
        print(d,min(values),max(values),"below 1mm",sum(x<1 for x in values),"overlap",sum(x<0 for x in values))
    print(next(r for r in data if r["sku"]=="LitEnergyDrinkClassic"))
