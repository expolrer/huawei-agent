"""Training-reference instance grounding; runtime inputs contain no simulator truth."""
import cv2
import numpy as np

from grounding_v3 import ReferenceGrounder, image_url
from reference_candidates import propose, foreground_points

VERSION = 'rgb_single_instance_support_sam_v4a_fanta_only'


def projected_support(template, box, shape):
    height, width = shape
    x1,y1,x2,y2 = np.rint(box).astype(int)
    if x2 <= x1 or y2 <= y1:
        raise ValueError('Degenerate proposal')
    alpha = cv2.resize((template[...,3]>0).astype(np.uint8),(x2-x1,y2-y1),interpolation=cv2.INTER_NEAREST)
    result = np.zeros(shape,np.uint8)
    left,top,right,bottom = max(0,x1),max(0,y1),min(width,x2),min(height,y2)
    if left < right and top < bottom:
        result[top:bottom,left:right] = alpha[top-y1:bottom-y1,left-x1:right-x1]
    return result


def tight_box(mask):
    ys,xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError('Empty foreground support')
    return [int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]


def instance_candidates(rgb,templates,gripper_pixel):
    point=np.asarray(gripper_pixel,dtype=float)
    if point.shape!=(2,) or not np.isfinite(point).all():
        raise ValueError('A finite calibrated gripper pixel is required')
    candidates=propose(rgb,templates,limit=24)
    for row in candidates:
        support=projected_support(templates[row['template_index']],row['bbox'],rgb.shape[:2])
        ys,xs=np.nonzero(support)
        distance=np.sqrt((xs-point[0])**2+(ys-point[1])**2)
        row['foreground_distance_px']=float(distance.min())
        row['support_bbox']=tight_box(support)
        row['rank_score']=row['foreground_distance_px']+max(0,row['rgb_distance'])*rgb.shape[1]*.5
    return sorted(candidates,key=lambda row:row['rank_score'])


def negative_points(candidates,selected,templates,shape):
    support=projected_support(templates[selected['template_index']],selected['bbox'],shape)
    allowed=cv2.dilate(support,np.ones((7,7),np.uint8))>0
    points=[]
    for candidate in candidates:
        if candidate is selected:
            continue
        candidate_support=projected_support(templates[candidate['template_index']],candidate['bbox'],shape)
        if np.logical_and(candidate_support,support).sum()>0:
            continue
        for x,y in foreground_points(templates[candidate['template_index']],candidate['bbox']):
            xi,yi=int(round(x)),int(round(y))
            if 0<=yi<shape[0] and 0<=xi<shape[1] and not allowed[yi,xi]:
                if all(np.linalg.norm(np.asarray([x,y])-np.asarray(old))>=5 for old in points):
                    points.append([float(x),float(y)])
            if len(points)>=16:
                return points
    return points


class InstanceGrounder(ReferenceGrounder):
    def locate_candidates(self,rgb,product,reference,templates,gripper_pixel=None,verify_sku=True):
        candidates=instance_candidates(rgb,templates,gripper_pixel)
        if not candidates:
            raise ValueError('No training-reference RGB candidate')
        selected=candidates[0]
        x1,y1,x2,y2=selected['support_bbox']
        result={}
        if verify_sku:
            crop=rgb[y1:y2,x1:x2]
            result=self.request([
                {'type':'text','text':f'Verify the exact product SKU {product}. Image 1 is a training reference; image 2 is one proposed current package beside the robot gripper. Compare shape, color and label. Do not substitute an adjacent package. Return JSON only: {{"match":true,"description":"evidence"}} or {{"match":false,"description":"mismatch or not visible"}}.'},
                {'type':'image_url','image_url':{'url':image_url(reference)}},
                {'type':'image_url','image_url':{'url':image_url(crop)}},
            ])
            if result.get('match') is not True:
                raise ValueError('Qwen rejected the exact SKU candidate')
        h,w=rgb.shape[:2]
        result.update(version=VERSION,visible=True,sku_verified=verify_sku,
                      bbox_2d=(np.asarray(selected['support_bbox'])*1000/[w,h,w,h]).tolist(),
                      foreground_points=foreground_points(templates[selected['template_index']],selected['bbox']),
                      negative_points=negative_points(candidates[:8],selected,templates,rgb.shape[:2]),
                      candidates=candidates[:8],runtime_truth_inputs=False)
        return result


def segment_instance(predictor,rgb,box,positive_points,background_points=()):
    height,width=rgb.shape[:2]
    x1,y1,x2,y2=np.asarray(box,dtype=float)
    margin=max(24.,x2-x1,y2-y1)
    left,top=max(0,int(x1-margin)),max(0,int(y1-margin))
    right,bottom=min(width,int(np.ceil(x2+margin))),min(height,int(np.ceil(y2+margin)))
    bounds=np.asarray([x1-left,y1-top,x2-left,y2-top])
    positives=np.asarray(positive_points,dtype=np.float32).reshape(-1,2)
    if not len(positives):
        raise ValueError('Foreground anchors are required')
    negatives=np.asarray(background_points,dtype=np.float32).reshape(-1,2)
    negatives=np.asarray([p for p in negatives if left<=p[0]<right and top<=p[1]<bottom
                          and np.linalg.norm(positives-p,axis=1).min()>3],dtype=np.float32).reshape(-1,2)
    points=np.concatenate([positives,negatives])-[left,top]
    labels=np.concatenate([np.ones(len(positives),np.int32),np.zeros(len(negatives),np.int32)])
    predictor.set_image(rgb[top:bottom,left:right])
    try:
        masks,scores,_=predictor.predict(box=bounds,point_coords=points,point_labels=labels,multimask_output=True)
    finally:
        predictor.reset_image()
    ranked=[]
    for mask,score in zip(masks,scores):
        count,components,_,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
        votes=np.zeros(count,np.int32)
        for x,y in points[:len(positives)]:
            xi,yi=int(round(x)),int(round(y))
            if 0<=yi<mask.shape[0] and 0<=xi<mask.shape[1]:
                votes[components[yi,xi]]+=1
        votes[0]=0
        if count<=1 or votes.max()<max(1,int(np.ceil(len(positives)*.6))):
            continue
        component=components==int(votes.argmax())
        negative_hits=0
        for x,y in points[len(positives):]:
            xi,yi=int(round(x)),int(round(y))
            negative_hits+=bool(component[yi,xi])
        bx1,by1,bx2,by2=tight_box(component)
        intersection=np.maximum(0,np.minimum([bx2,by2],bounds[2:])-np.maximum([bx1,by1],bounds[:2])).prod()
        union=(bx2-bx1)*(by2-by1)+np.prod(bounds[2:]-bounds[:2])-intersection
        alignment=float(intersection/max(1,union))
        rank=alignment+.25*float(score)-negative_hits
        ranked.append((rank,negative_hits,component))
    if not ranked:
        raise ValueError('SAM did not preserve foreground anchors')
    _,hits,mask=max(ranked,key=lambda x:x[0])
    if hits:
        raise ValueError('SAM merged a neighboring instance')
    result=np.zeros((height,width),np.uint8);result[top:bottom,left:right]=mask
    return result
