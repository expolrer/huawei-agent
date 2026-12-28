"""Kinematics for the archived Fetch single arm, in the base frame."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

bounds=np.array([[-.94,.94],[-1.21,1.50],[-3.12,3.12],[-2.24,2.24],[-3.12,3.12],[-2.14,2.14],[-3.12,3.12]]).T
links=np.array([[.03265,0,.72601],[.117,0,.06],[.219,0,0],[.133,0,0],[.197,0,0],[.1245,0,0],[.1385,0,0]])
unit=np.eye(3)[[2,1,0,1,0,1,0]]
def tool(q,lift):
    r=np.eye(3)
    pos=np.array([0.,0.,lift])
    axes=[]
    centers=[]
    for segment,axis,rot in zip(links,unit,Rotation.from_rotvec(unit*np.array(q)[:,None]).as_matrix()):
        pos+=r@segment
        axes.append(r@axis)
        centers.append(pos.copy())
        r=r@rot
    return pos+.16645*r[:,0],r,np.array(axes),np.array(centers)

def solve(last,lift,offset,target,up=np.array([0.,0.,1.]),weight=.003):
    def calc(q,jac=False):
        tcp,r,axes,centers=tool(q,lift)
        point=tcp+r@offset
        if jac:
            return np.vstack([np.cross(axes,point-centers).T,.22*np.cross(axes,r[:,2]).T,weight*np.eye(7)])
        return np.r_[point-target,.22*(r[:,2]-up),weight*(q-last)]
    result=least_squares(calc,last,jac=lambda q:calc(q,True),bounds=bounds,max_nfev=36)
    return result.x,np.linalg.norm(result.fun[:3]),np.linalg.norm(result.fun[3:6])/.22

def interpolate(q,lift,offset,goal,n=65):
    tcp,r,_,_=tool(q,lift)
    start=tcp+r@offset
    points=[]
    for t in np.arange(1,n+1)/n:
        xyz=(1-t)*start+t*goal
        j,e,tilt=solve(q,lift,offset,xyz)
        if max(abs(j-q))>.23 or e>.002 or tilt>.03:
            raise ValueError((round(t,3),round(e,4),round(tilt,3),np.round(j,3)))
        points.append(j)
        q=j
    return np.array(points)

if __name__=='__main__':
    from pathlib import Path
    import json
    runs=Path(__file__).resolve().parent.parent
    trace=json.loads(next((runs/'nofeed_BlackCoffeeCan96.4fofDLLE').rglob('second/trace.json')).read_bytes())
    q=np.array(trace[-1]['arm'])
    close=np.array(next(r['arm'] for r in trace if r['grip']==-1.))
    pos,r,_,_=tool(close,.45)
    offset=r.T@(np.array([.969,-.0033,.97978])-pos)
    print('close',pos,r,'offset',offset,'end',tool(q,.45)[0])
    for z in (.715,.692,.65,.61,.57):
        winners=[]
        for x in (.368,.33,.29,.25):
            for y in (.165,.21,.25,.29,.33):
                if np.linalg.norm(np.array([x,y])-[.374,.187])<.095:continue
                try:w=interpolate(q,.45,offset,np.array([x,y,z]),38)
                except ValueError as e:last=e;continue
                winners.append([x,y])
        print(z,winners or last)
