"""Refine an RGB proposal with local-context SAM; no reference/GT masks needed."""
import numpy as np


def segment_candidate(predictor, rgb, box, foreground_points=None):
    height,width=rgb.shape[:2]
    x1,y1,x2,y2=np.asarray(box,dtype=float)
    margin=max(24.,x2-x1,y2-y1)
    left,top=max(0,int(x1-margin)),max(0,int(y1-margin))
    right,bottom=min(width,int(np.ceil(x2+margin))),min(height,int(np.ceil(y2+margin)))
    crop=rgb[top:bottom,left:right]
    bounds=np.asarray([x1-left,y1-top,x2-left,y2-top])
    point=np.array([[(x1+x2)/2-left,(y1+y2)/2-top]],dtype=np.float32)
    if foreground_points is not None:
        point=np.asarray(foreground_points,dtype=np.float32)-[left,top]
    predictor.set_image(crop)
    masks,scores,_=predictor.predict(box=bounds,point_coords=point,
                                     point_labels=np.ones(len(point),dtype=np.int32),multimask_output=foreground_points is None)
    predictor.reset_image()
    # The proposal is a single package: reject a mask covering its whole shelf/robot.
    inside=np.zeros(crop.shape[:2],bool)
    inside[max(0,int(bounds[1])-2):min(crop.shape[0],int(np.ceil(bounds[3]))+2),
           max(0,int(bounds[0])-2):min(crop.shape[1],int(np.ceil(bounds[2]))+2)]=True
    ranking=[]
    for mask,score in zip(masks,scores):
        ys,xs=np.nonzero(mask)
        if not len(xs):
            ranking.append(-1e6)
            continue
        extent=np.array([xs.min(),ys.min(),xs.max()+1,ys.max()+1])
        intersection=np.maximum(0,np.minimum(extent[2:],bounds[2:])-np.maximum(extent[:2],bounds[:2])).prod()
        union=np.prod(extent[2:]-extent[:2])+np.prod(bounds[2:]-bounds[:2])-intersection
        alignment=float(intersection/max(1.,union))
        outside=float(np.logical_and(mask,~inside).sum())/max(1,int(mask.sum()))
        ranking.append(alignment+0.25*float(score)-outside)
    mask=masks[int(np.argmax(ranking))]
    result=np.zeros((height,width),np.uint8)
    result[top:bottom,left:right]=mask.astype(np.uint8)
    if not result.any():
        raise ValueError("Local SAM produced an empty mask")
    return result
