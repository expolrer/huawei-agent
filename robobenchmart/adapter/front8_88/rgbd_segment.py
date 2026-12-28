"""CPU RGB-D segmentation for fixed-station front-row simulation."""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(rgb, depth, box):
    if rgb.shape != (256,256,3) or depth.shape != (256,256):
        raise ValueError("uncalibrated camera")
    x,y,w,h = box
    a = rgb[y:y+h,x:x+w].astype(np.float32)
    z = depth[y:y+h,x:x+w].astype(np.float32)
    j,i = np.indices(z.shape)
    channels = [i,j,z,*a.transpose(2,0,1)]
    for size in (3,7):
        kernel = np.ones((size,size),np.uint8)
        channels += [z-cv2.erode(z,kernel),cv2.dilate(z,kernel)-z]
    for axis in (0,1):
        for shift in (-2,2):
            neighbor = np.take(z,np.arange(z.shape[axis])+shift,axis=axis,mode="clip")
            channels.append(z-neighbor)
    return np.stack(channels,-1).astype(np.float32).reshape(w*h,-1)


class Segment:
    def __init__(self, folder):
        meta = json.loads((folder/"model.json").read_bytes())
        assert sha(folder/"trees.xml")==meta["sha"]
        self.box = meta["box"]
        self.net = cv2.ml.RTrees_load(str(folder/"trees.xml"))

    def __call__(self, rgb, depth):
        x,y,w,h = self.box
        _, labels = self.net.predict(features(rgb,depth,self.box))
        mask = np.zeros_like(depth,dtype=np.uint8)
        mask[y:y+h,x:x+w] = labels.reshape(h,w)
        mask[depth==0] = 0
        return mask


def run(data, out):
    gate = data/"gate.json"
    assert sha(gate)=="61d36fe4f38dd194c3f741a8dd3b5a6fb23dd790359a3f1da4bceb0fdf1a5033"
    assert sha(data/"planned.csv")=="6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68"
    manifest = json.loads(gate.read_bytes())["manifest"]
    rows = list(csv.DictReader((data/"planned.csv").open()))
    train = [i for i,r in enumerate(rows) if r["split"]=="train" and i%10==0]
    val = [i for i,r in enumerate(rows) if r["split"]=="val"]
    assert len(train)==32 and len(val)==40 and not set(val)&set(train)
    def episode(i):
        key = f"accepted/{i:03}/ep.npz"
        assert sha(data/key)==manifest[key]
        with np.load(data/key) as z:
            return tuple(z[k] for k in ("head_rgb","head_depth_raw_mm","head_mask"))
    out.mkdir()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(1222)
    samples = []
    union = np.zeros((256,256),dtype=bool)
    for i in train:
        rgb,depth,truth = episode(i)
        union |= truth.any(0)
        for j in range(0,len(truth),8):
            samples.append((rgb[j].copy(),depth[j].copy(),truth[j].copy()))
    x,y,w,h = cv2.boundingRect(union.astype(np.uint8))
    box = x-10,y-10,w+20,h+20
    assert x>=10 and y>=10 and x+w<=246 and y+h<=246
    x,y,w,h = box
    rng = np.random.default_rng(1222)
    xs,ys = [],[]
    for rgb,depth,truth in samples:
        label = truth[y:y+h,x:x+w].ravel()
        keep = (label!=0) | (rng.random(len(label))<.12)
        xs.append(features(rgb,depth,box)[keep])
        ys.append(label[keep])
    net = cv2.ml.RTrees_create()
    net.setMaxDepth(18)
    net.setMinSampleCount(3)
    net.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,32,0))
    assert net.train(np.vstack(xs),cv2.ml.ROW_SAMPLE,np.concatenate(ys).astype(np.int32))
    net.save(str(out/"trees.xml"))
    meta = dict(box=box,train=train,val=val,sha=sha(out/"trees.xml"),source=sha(Path(__file__)))
    (out/"model.json").write_text(json.dumps(meta))
    print(meta["sha"],box,flush=True)
    segment = Segment(out)
    report = []
    for i in val:
        rgb,depth,truth = episode(i)
        for j in range(len(truth)):
            mask = segment(rgb[j],depth[j])
            gt = truth[j]
            hit = int((mask & gt).sum())
            size,total = int(mask.sum()),int(gt.sum())
            report.append(dict(id=i,sku=rows[i]["sku"],frame=j,pred=size,gt=total,hit=hit,
                               iou=hit/max(1,size+total-hit)))
        print(i,flush=True)
    (out/"validation.json").write_text(json.dumps(report,allow_nan=False))
    print("finished",sha(out/"validation.json"),flush=True)


if __name__=="__main__":
    data = Path(__file__).resolve().parents[1]/"front400_v2"
    run(data,data/"rgbd_front01")
