import numpy as np
from mplib.collision_detection.fcl import CollisionRequest
CONTACT_REQUEST=CollisionRequest(num_max_contacts=100,enable_contact=True)
def contact_depths(world):
    result={}
    for collision in world.check_collision(CONTACT_REQUEST):
        pair=tuple(sorted([collision.link_name1,collision.link_name2]))
        contacts=collision.res.get_contacts()
        if not contacts:raise ValueError('Collision depth unavailable')
        depths=[float(c.penetration_depth) for c in contacts]
        if not np.isfinite(depths).all() or min(depths)<0:raise ValueError('Invalid contact depth')
        result[pair]=max(result.get(pair,0.),max(depths))
    return result
def validate_contact_escape(world,targets,initial):
    previous=dict(initial);cleared=set()
    for index,q in enumerate(targets):
        world.set_qpos_all(q);current=contact_depths(world)
        for pair,depth in current.items():
            if pair not in initial or pair in cleared or depth>previous.get(pair,0.)+.0001:
                raise ValueError('New/recurrent/increasing collision: '+str(dict(index=index,pair=pair,depth=depth)))
            if index>=len(targets)//2:raise ValueError('Support contact did not clear during withdrawal')
            previous[pair]=min(previous[pair],depth)
        cleared.update(set(initial)-set(current))
    if set(initial)-cleared:raise ValueError('Support contact not cleared')
