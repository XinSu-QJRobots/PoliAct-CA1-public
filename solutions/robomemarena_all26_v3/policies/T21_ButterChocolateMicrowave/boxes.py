"""Recover printed package tops, support height, identities and grasp axes."""
from dataclasses import dataclass
import cv2
import numpy as np
from .geometry import plane, project, unit

# Approximate dimensions of the two small cartons as observed on the table.
THICKNESS=np.array([.0115,.022])
SIZES=np.array([[.038,.076],[.049,.085]])


@dataclass
class Box:
    top: np.ndarray
    jaw: np.ndarray
    size: np.ndarray
    scores: np.ndarray
    confidence: float


def appearance(rgb):
    r,g,b=rgb.reshape(-1,3).astype(float).T
    orange=(r>95)&(r>1.55*g)&(b<.32*r)
    ink=(r>1.21*g)&(g>.85*b)&(r<113)&(r>31)
    blue=(b>1.08*r)&(b>50)
    return np.array([4*orange.mean()+blue.mean(),1.35*ink.mean()+.48*(r<85).mean()-.8*orange.mean()])


def regions(cam):
    rgb=cam.rgb
    r,g,b=cv2.split(rgb)
    m=(rgb.max(2)<127)|(r>1.43*g)|(b>1.1*r)
    m=cv2.morphologyEx(m.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),'uint8'))
    H,W=m.shape
    for c in cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(c)
        if x<1 or y<1 or x+w>=W-1 or y+h>=H-1 or w*h<.00038*W*H or w*h>.24*W*H:
            continue
        hull=cv2.convexHull(c)
        if cv2.contourArea(hull)<w*h*.47:
            continue
        mask=np.zeros((h,w),'uint8')
        cv2.drawContours(mask,[hull-np.int32([x,y])],-1,1,-1)
        pix=rgb[y:y+h,x:x+w][mask>0]
        scores=appearance(pix)
        if pix.std(axis=0).mean()<10 or max(scores)<.16:
            continue
        yield hull[:,0,:]+.5,scores,pix.std(axis=0).mean()


def rectangle(pts):
    rect=cv2.minAreaRect(np.ascontiguousarray(pts[:,:2],'f'))
    corners=cv2.boxPoints(rect)
    sides=np.diff(corners[:3],axis=0)
    lens=np.linalg.norm(sides,axis=1)
    return np.array(rect[0]),unit(np.r_[sides[np.argmin(lens)],0.]),np.sort(lens)


def support(points,cams,hand):
    # The labels carry the most texture. Triangulate their planes and subtract
    # package thickness instead of treating a printed upper face as tabletop.
    points=points[(points[:,2]<hand[2]-.09)&(points[:,2]>hand[2]-.56)]
    if len(points)<3:
        return None
    estimates=[]
    for cam in cams:
        pixels=project(cam,points)
        for hull,scores,_ in regions(cam):
            lo,hi=hull.min(0),hull.max(0)
            sample=points[np.all((pixels>=lo)&(pixels<=hi),axis=1)]
            if len(sample)<3:
                continue
            z=np.median(sample[:,2])
            inliers=sample[abs(sample[:,2]-z)<.006,2]
            if len(inliers)<3:
                continue
            z=float(np.median(inliers))
            _,_,size=rectangle(plane(cam,hull,z))
            k=int(np.argmax(scores-12*np.linalg.norm(SIZES-size,axis=1)))
            if np.linalg.norm(size-SIZES[k])<.036:
                estimates.append(z-THICKNESS[k])
    return float(np.median(estimates)) if estimates else None


def observe(cam,table,front=False,recover=False):
    found=[]
    for hull,scores,texture in regions(cam):
        kind=int(scores[0]<scores[1])
        height=THICKNESS[kind]
        z=table+height
        center,jaw,size=rectangle(plane(cam,hull,z))
        shapes=SIZES
        if recover and not front:
            # A slipped box can stand on a narrow edge. Fit the other two
            # faces in a top view and use the remaining dimension as height.
            poses=[(height,SIZES)]
            for dim in (0,1):
                alternative=np.column_stack([THICKNESS,SIZES[:,1-dim]])
                poses.append((SIZES[kind,dim],alternative))
            def fit(pose):
                h,expected=pose
                _,_,footprint=rectangle(plane(cam,hull,table+h))
                return np.linalg.norm(footprint-expected[kind])+.12*(h-height)
            height,shapes=min(poses,key=fit)
            z=table+height
            center,jaw,size=rectangle(plane(cam,hull,z))
        short,long=(.009,.030) if recover else (.017,.045)
        if not short<size[0]<.078 or not long<size[1]<.133:
            continue
        # Projecting the visible side at top height biases the centre away
        # from the eye. Compensate for half its projected thickness.
        ray=cam.camera_to_world[:3,3]-np.r_[center,z]
        if ray[2]>.015:
            center-=ray[:2]/ray[2]*height*.48
        scores=scores-18*np.linalg.norm(shapes-size,axis=1)
        conf=min(1.,texture/42.)-(.32 if front else 0.)-.14*np.linalg.norm(ray[:2])
        found.append(Box(np.r_[center,z],jaw,size,scores,conf))
    return found


def choose(candidates,kind,oven=None,near=None):
    feasible=[]
    for box in candidates:
        if oven is not None:
            x,y,h=oven.local(box.top)
            if y>-.025 and abs(x)<.61*oven.width:
                continue
        score=box.confidence+box.scores[kind]-.42*box.scores[1-kind]
        if near is not None:
            dist=np.linalg.norm(box.top[:2]-near[:2])
            if dist>.065:
                continue
            score-=17*dist
        feasible.append((score,box))
    return max(feasible,key=lambda e:(e[0],-e[1].size[1]))[1] if feasible else None


def visible(cam,p,kind,radius=.041):
    uv=project(cam,[p,p+cam.camera_to_world[:3,0]*radius])
    x,y=np.round(uv[0]).astype(int)
    r=max(3,int(np.linalg.norm(uv[1]-uv[0])))
    if min(x+r,y+r)<=0:
        return False
    roi=cam.rgb[max(y-r,0):y+r,max(x-r,0):x+r]
    if not roi.size:
        return False
    red,green,blue=roi.reshape(-1,3).astype(float).T
    # Side printing is much darker when an edge-on carton shades the camera.
    mark=(red>1.45*green)&(red>1.45*blue)&(red>(24 if kind==0 else 28))
    return np.count_nonzero(mark)>max(4,.011*len(red))
