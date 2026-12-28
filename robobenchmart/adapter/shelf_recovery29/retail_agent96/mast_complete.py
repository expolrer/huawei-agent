"""Visual-only nested sleeves driven by the Fetch torso. No physics components."""
import numpy as np
import sapien
from scipy.spatial.transform import Rotation

def pose(m):
    return sapien.Pose(p=m[:3,3],q=np.roll(Rotation.from_matrix(m[:3,:3]).as_quat(),1))

class TelescopicMast:
    def __init__(self,scene):
        self.parts=[]
        blue=[.025,.195,.365,1]
        silver=[.54,.60,.65,1]
        graphite=[.055,.075,.095,1]
        for i,(dx,dy) in enumerate([(.057,.131),(.046,.104)]):
            entity=sapien.Entity()
            entity.name=f'torso_sleeve_{i+1}'
            body=sapien.render.RenderBodyComponent()
            def box(half,pos,color):
                mat=sapien.render.RenderMaterial(base_color=color,roughness=.54,metallic=.22)
                shape=sapien.render.RenderShapeBox(half,mat)
                shape.local_pose=sapien.Pose(p=pos)
                body.attach(shape)
            box([dx,dy,.209],[0,0,.219],blue if i==0 else silver)
            for side in [-1,1]:
                for edge in [-1,1]:
                    box([.005,.0018,.194],[edge*(dx-.012),side*dy,.216],silver if i==0 else graphite)
            box([dx+.003,dy+.003,.007],[0,0,.426],graphite)
            entity.add_component(body)
            scene.add_entity(entity)
            self.parts.append(entity)

        # Front guards overlap across the full 900 mm stroke, including the two end stops.
        self.guards=[]
        for i in range(3):
            entity=sapien.Entity()
            entity.name=f'front_guard_{i}'
            body=sapien.render.RenderBodyComponent()
            width=.143-.015*i
            back=-.037-.013*i
            nose=.034-.004*i
            box([(nose-back)/2,width,.167],[(nose+back)/2,0,.163],[.033,.047,.060,1])
            box([(nose-back)/2+.001,width+.002,.004],[(nose+back)/2,0,.330],[.095,.115,.135,1])
            for side in [-1,1]:
                box([.004,.001,.155],[nose-.008,side*width,.162],[.11,.14,.16,1])
            entity.add_component(body)
            scene.add_entity(entity)
            self.guards.append(entity)

    def update(self,fixed,moving):
        height=(fixed[:3,2]@(moving[:3,3]-fixed[:3,3]))
        if not -.001<=height<=.901:
            raise ValueError('torso outside calibrated travel')
        for k,part in enumerate(self.parts,1):
            m=fixed.copy()
            m[:3,3]=fixed[:3,:3]@[-.100,0,height*k/3]+fixed[:3,3]
            part.set_pose(pose(m))
        for k,part in enumerate(self.guards):
            m=fixed.copy()
            m[:3,3]=fixed[:3,:3]@[0,0,height*k/3]+fixed[:3,3]
            part.set_pose(pose(m))
        return float(height)

def overlaps(h):
    return np.array([.44330579-.010-h/3,.433-.010-h/3,.433-.02850-h/3])
