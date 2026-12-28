"""Join pose-layered IK branches without accepting a joint discontinuity."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Node:
    q: np.ndarray
    previous: "Node | None" = None
    cost: float = 0.


def parent_path(node):
    path=[]
    while node is not None:
        path.append(node.q)
        node=node.previous
    return path[::-1]


def advance(nodes, frame, solve, clear, *, beam=3, jump=.23):
    """Keep nearby collision-checked transitions and preserve different postures."""
    successors=[]
    for node in nodes:
        for candidate in solve(frame,node.q):
            q=np.asarray(candidate,dtype=float)
            if (q.shape!=node.q.shape or not np.isfinite(q).all()
                    or np.max(abs(q-node.q))>jump or not clear(node.q,q)):
                continue
            successors.append(Node(q,node,node.cost+float(np.linalg.norm(q-node.q))))
    kept=[]
    for node in sorted(successors,key=lambda n:n.cost):
        if all(np.max(abs(n.q-node.q))>=.10 for n in kept):
            kept.append(node)
            if len(kept)>=beam:
                break
    return kept


def search_pose_layers(frames, start, goals, solve, clear, *, beam=3, jump=.23,
                       bridge_layers=(), bridge_limit=0):
    """Search from both ends of the same geometry and only join at a common layer."""
    start=np.asarray(start,dtype=float)
    goals=[np.asarray(q,dtype=float) for q in goals]
    if (len(frames)<2 or start.shape!=(7,) or not np.isfinite(start).all() or not goals
            or any(q.shape!=start.shape or not np.isfinite(q).all() for q in goals)
            or not isinstance(beam,int) or beam<1 or not np.isfinite(jump) or not jump>0.):
        raise ValueError("bidirectional search needs pose layers, a start and at least one goal")
    if not isinstance(bridge_limit,int) or bridge_limit<0:
        raise ValueError("invalid bridge search limit")
    front={0:[Node(start)]}
    back={len(frames)-1:[Node(q) for q in goals[:beam]]}
    i,j=0,len(frames)-1
    failed_f=failed_b=None
    while True:
        common=set(front)&set(back)
        for k in sorted(common):
            pairs=sorted(((float(np.max(abs(a.q-b.q))),a.cost+b.cost,a,b)
                          for a in front[k] for b in back[k]),key=lambda p:p[:2])
            for distance,_,a,b in pairs:
                if distance<=jump and clear(a.q,b.q):
                    path=parent_path(a)+parent_path(b)[::-1]
                    return dict(status="continuous_ik_join",layer=k,join_jump_rad=distance,
                                forward_last=i,reverse_first=j,joint_waypoints=np.asarray(path))
        if (failed_f is not None or i==len(frames)-1) and (failed_b is not None or j==0):
            break
        if failed_f is None and i<len(frames)-1:
            step=advance(front[i],frames[i+1],solve,clear,beam=beam,jump=jump)
            if step:
                i+=1
                front[i]=step
            else:
                failed_f=i+1
        if failed_b is None and j>0:
            step=advance(back[j],frames[j-1],solve,clear,beam=beam,jump=jump)
            if step:
                j-=1
                back[j]=step
            else:
                failed_b=j-1
    gap=min((float(np.max(abs(a.q-b.q))) for k in set(front)&set(back)
             for a in front[k] for b in back[k]),default=None)
    bridges=[]
    if bridge_limit:
        shared=set(front)&set(back)&set(bridge_layers)
        pairs=sorted(((float(np.max(abs(a.q-b.q))),a.cost+b.cost,k,a,b)
                      for k in shared for a in front[k] for b in back[k]),key=lambda p:p[:3])
        for distance,_,k,a,b in pairs:
            if any(abs(t["layer"]-k)<8 for t in bridges):
                continue
            bridges.append(dict(layer=k,largest_joint_difference_rad=distance,
                                prefix=np.asarray(parent_path(a)),suffix=np.asarray(parent_path(b)[::-1])))
            if len(bridges)>=bridge_limit:
                break
    return dict(status="no_continuous_ik_join",forward_last=i,reverse_first=j,forward_failed=failed_f,
                reverse_failed=failed_b,common_layers=sorted(set(front)&set(back)),smallest_join_jump_rad=gap,
                bridges=bridges)
