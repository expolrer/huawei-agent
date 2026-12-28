"""Independent triangle intersection observer for the full simulated shelf."""
import numpy as np


def candidates(centers, radii, n_goods):
    # First item is the target. Last item is the shelf. Never test the
    # intended grasp or the target resting on its own shelf.
    src=np.r_[0,n_goods:len(centers)-1]
    dst=np.r_[1:n_goods,len(centers)-1]
    hit=(np.abs(centers[src,None]-centers[dst])<=radii[src,None]+radii[dst]).all(axis=-1)
    hit[0,-1]=False
    i,j=np.nonzero(hit)
    return zip(src[i],dst[j])


class SurfaceAudit:
    def __init__(self,products,target,links,shelf):
        import fcl
        from scene_alignment_audit import mesh_in_actor_frame
        from stock_contact_audit import ARM_LINKS
        arm=[x for x in links if x.name in ARM_LINKS]
        order=[target]+[x for x in products.values() if x is not target]+arm+[shelf]
        if len(products)!=108 or len(order)!=119 or {x.name for x in arm}!=set(ARM_LINKS):
            raise ValueError("missing surface audit participant")
        self.fcl=fcl
        self.entities=[]
        self.objects=[]
        self.names=[]
        bounds=[]
        for x in order:
            entity=getattr(x._objs[0],"entity",x._objs[0])
            self.entities.append(entity)
            self.names.append(entity.name)
            mesh,_=mesh_in_actor_frame(x)
            if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
                raise ValueError("invalid rendered mesh")
            model=fcl.BVHModel()
            model.beginModel(len(mesh.faces),len(mesh.vertices))
            model.addSubModel(np.asarray(mesh.vertices,dtype=np.float64),np.asarray(mesh.faces,dtype=np.int32))
            model.endModel()
            self.objects.append(fcl.CollisionObject(model))
            bounds.append(mesh.bounds)
        self.center=np.mean(bounds,axis=1)
        self.radius=np.ptp(bounds,axis=1)/2
        self.steps=self.tests=0
        self.hits={}

    def sample(self,phase):
        self.steps+=1
        frames=np.stack([x.pose.to_transformation_matrix() for x in self.entities])
        if not np.isfinite(frames).all():
            raise ValueError("invalid surface transform")
        rotation=frames[:,:3,:3]
        centers=np.einsum("nij,nj->ni",rotation,self.center)+frames[:,:3,3]
        radii=np.einsum("nij,nj->ni",abs(rotation),self.radius)
        f=self.fcl
        updated=set()
        for i,j in candidates(centers,radii,108):
            for k in (i,j):
                if k not in updated:
                    self.objects[k].setTransform(f.Transform(rotation[k].astype(float),frames[k,:3,3].astype(float)))
                    updated.add(k)
            self.tests+=1
            if f.collide(self.objects[i],self.objects[j],f.CollisionRequest(),f.CollisionResult()):
                row=self.hits.setdefault((phase,i,j),dict(phase=phase,first=self.steps,
                    pair=[self.names[i],self.names[j]],count=0))
                row["count"]+=1
                row["last"]=self.steps

    def report(self):
        return dict(steps=self.steps,tests=self.tests,hits=list(self.hits.values()))
