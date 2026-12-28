import json
import numpy as np

def bodies(env,products):
    bodies={'robot/'+link.name:link._objs[0].entity for link in env.agent.robot.get_links()}
    bodies.update({k:obj._objs[0].entity for k,obj in products.items()})
    return bodies

class Tracks:
    def __init__(self,env,world,out,products):
        self.env=env.unwrapped
        self.inv=np.linalg.inv(world)
        self.items=bodies(self.env,products)
        self.keys=list(self.items)
        self.out=out
        (out/'entities.json').write_text(json.dumps(self.keys))
        self.buf=(out/'poses.f32').open('xb')
        self.log=(out/'frames.jsonl').open('x')
        self.index=self.count=0
        self.stage='arrival'
        self.old=self.env.step
        def step(*args,**kwargs):
            result=self.old(*args,**kwargs)
            poses=np.array([e.pose.to_transformation_matrix() for e in self.items.values()],dtype=np.float32)
            self.buf.write(poses.tobytes())
            def xyz(name):
                return (self.inv@poses[self.keys.index('robot/'+name)])[:3,3].tolist()
            self.log.write(json.dumps([self.count,self.index,self.stage,xyz('base_link'),xyz('gripper_link')])+'\n')
            self.count+=1
            return result
        self.env.step=step
    def close(self):
        self.env.step=self.old
        self.log.close()
        self.buf.close()
