"""Shelf-facing grasps filtered by the physical Fetch jaw width."""
import numpy as np
from mani_skill.examples.motionplanning.base_motionplanner.utils import get_actor_obb


def generate_grasps(base,actor,count=10,depth=.03,z_offset=0.):
    obb=get_actor_obb(actor)
    transform=np.asarray(obb.primitive.transform)
    center=transform[:3,3]
    extents=np.asarray(obb.primitive.extents)
    front=np.asarray(base.directions_to_shelf[0],dtype=float).copy()
    front[2]=0;front/=np.linalg.norm(front)
    poses=[]
    for tilt in [0.,-.18,.18,-.35,.35]:
        approach=front*np.cos(tilt)+np.array([0,0,np.sin(tilt)])
        closing=np.cross(approach,[0.,0.,1.]);closing/=np.linalg.norm(closing)
        width=float(np.abs(transform[:3,:3].T@closing)@extents)
        # Physical inner opening is about 99 mm; leave a 4 mm margin.
        if width>.095:continue
        for shift in [0.,-.015,.015]:
            position=center+np.array([0.,0.,z_offset+shift])
            poses.append(base.agent.build_grasp_pose(approach,closing,position))
    return center,front,poses
