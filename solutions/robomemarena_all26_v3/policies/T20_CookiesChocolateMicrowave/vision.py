"""Calibrated RGB geometry, tabletop stereo and package perception."""
from dataclasses import dataclass
import cv2
import numpy as np
from poliact.perception.rgb_geometry import (pixel_rays, project_points,
    triangulate_views_robust, intersect_horizontal_plane)

UP = np.array([0., 0., 1.])


def unit(x):
    return x / max(1e-8, np.linalg.norm(x))


def flat(x):
    return x - x[2]*UP


def plane(cam, uv, z):
    origin, dirs = pixel_rays(cam, np.asarray(uv, float).reshape(-1, 2))
    return origin + dirs*((z-origin[2]) / (dirs[:, 2:3]+1e-10))


def project(cam, points):
    return project_points(cam, np.asarray(points).reshape(-1, 3))[0]


def warp(cam, origin, right, up, width, height, scale=550):
    w,h = int(width*scale),int(height*scale)
    corners = [origin, origin+width*right, origin+width*right+height*up, origin+height*up]
    uv, depth = project_points(cam, np.array(corners))
    if min(depth)<.01:
        return None
    T = cv2.getPerspectiveTransform(np.float32(uv), np.float32([[0,h],[w,h],[w,0],[0,0]]))
    return cv2.warpPerspective(cam.rgb,T,(w,h),borderValue=(190,190,190))


def features(cam):
    gray = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2GRAY)
    key, desc = cv2.SIFT_create(nfeatures=950, contrastThreshold=.009).detectAndCompute(gray, None)
    return cam, np.array([k.pt for k in key]), desc


def correspondences(first, second):
    a, ka, da = first
    b, kb, db = second
    if da is None or db is None or min(len(da),len(db)) < 2:
        return []
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    points = []
    for m, n in pairs:
        if m.distance > .73*n.distance:
            continue
        try:
            p, error, _, _ = triangulate_views_robust([a,b], [ka[m.queryIdx],kb[m.trainIdx]], max_reproj_px=3., min_parallax_deg=4.)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        if error < .004 and np.all(np.isfinite(p)):
            points.append(p)
    return points


def support(points, tcp):
    if not len(points):
        return None
    p = np.array(points)
    p = p[(p[:,2] < tcp[2]-.09) & (p[:,2] > tcp[2]-.75) & (np.linalg.norm(p[:,:2]-tcp[:2], axis=1)<.75)]
    modes = []
    for z in np.unique(np.round(p[:,2], 3)):
        q = p[abs(p[:,2]-z)<.0045]
        if len(q)<3:
            continue
        spread = np.linalg.norm(np.ptp(q[:,:2],axis=0))
        modes.append((spread, len(q), float(np.median(q[:,2]))))
    if not modes:
        return None
    # Printed tops also carry many keypoints, but a small spatial footprint.
    broad = [m for m in modes if m[0]>.26]
    if broad:
        return max(broad,key=lambda m:min(m[0],.52)*np.log1p(m[1]))[2]
    return None


def wood_plane(a,b,tcp):
    # Texture alignment on low-saturation wood provides a fallback even when
    # SIFT only finds keypoints on the printed faces of the two packages.
    if np.linalg.norm(a.camera_to_world[:3,3]-b.camera_to_world[:3,3])<.05:
        return None
    def texture(cam):
        g = cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
        good = (g>96)&(np.ptp(cam.rgb,axis=2)<67)&(np.ptp(cam.rgb,axis=2)>9)
        return g-cv2.GaussianBlur(g,(0,0),5),good
    f,m = texture(a)
    g,n = texture(b)
    y,x = np.where(m & (abs(f)<6) & (abs(f)>.6))
    if len(x)<250:
        return None
    uv = np.stack([x,y],axis=1)[::max(1,len(x)//3000)]
    ref = f[uv[:,1],uv[:,0]]
    def evaluate(z):
        xy = project(b,plane(a,uv,z)).astype(np.float32).reshape(-1,1,2)
        values = cv2.remap(g,xy,None,cv2.INTER_LINEAR).ravel()
        ok = (cv2.remap(n.astype(np.uint8),xy,None,cv2.INTER_NEAREST).ravel()>0)&(abs(values)<6)
        return np.mean(np.minimum(np.abs(values[ok]-ref[ok]),3.)) if ok.sum()>len(ref)*.36 else 10.
    candidates = np.arange(tcp[2]-.58,tcp[2]-.16,.005)
    loss = np.array([evaluate(z) for z in candidates])
    if np.min(loss)>.95*np.median(loss):
        return None
    peak = candidates[np.argmin(loss)]
    return float(min(np.arange(peak-.006,peak+.007,.001),key=evaluate))


@dataclass
class Box:
    center: np.ndarray
    short: np.ndarray
    width: float
    length: float
    height: float
    scores: np.ndarray
    signature: np.ndarray


def appearance(rgb):
    hue, sat, val = cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
    strong = (sat>65)&(val>35)
    blue = np.mean(strong & (hue>93)&(hue<136))
    yellow = np.mean(strong & (hue>19)&(hue<38))
    red = np.mean(strong & ((hue<7)|(hue>170)))
    tan = np.mean(strong & (hue>=7)&(hue<=19)&(val>125))
    brown = np.mean(strong & (hue<20)&(val<126))
    white = np.mean((sat<60)&(val>160))
    return np.array([blue,yellow,red,tan,brown,white])


def packages(cam, table, oven, points=()):
    rgb = cam.rgb
    g = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    edges = cv2.Canny(cv2.GaussianBlur(g,(3,3),0),25,70)
    masks = [edges,np.uint8((hsv[:,:,1]>78)|(hsv[:,:,2]<106))*255]
    cloud = np.asarray(points).reshape(-1,3)
    items = []
    for mask in masks:
        joined = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        for c in cv2.findContours(joined,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(c)
            if area < .00048*g.size or area > .37*g.size:
                continue
            hull = cv2.convexHull(c).reshape(-1,2)
            rect = cv2.minAreaRect(np.float32(hull))
            corners = cv2.boxPoints(rect)
            T = cv2.getPerspectiveTransform(corners,np.float32([[0,0],[0,60],[60,60],[60,0]]))
            patch = cv2.warpPerspective(rgb,T,(60,60))[4:-4,4:-4]
            sig = appearance(patch)
            blue,yellow,red,tan,brown,white = sig
            if sig[:5].sum()<.14:
                continue
            cookie = yellow>.085 and red>.05
            height = .014 if cookie else .021
            p = intersect_horizontal_plane(cam,*rect[0],table+height*.75)
            if p is None:
                continue
            nearby = cloud[np.linalg.norm(cloud[:,:2]-p[:2],axis=1)<.049]
            heights = nearby[:,2]-table
            heights = heights[(heights>.007)&(heights<.102)]
            if len(heights)>=4:
                height = float(np.percentile(heights,75))
            pts = plane(cam,hull,table+height*.70)
            (x,y),(w,l),ang = cv2.minAreaRect(np.float32(pts[:,:2]))
            if w>l:
                w,l,ang = l,w,ang+90
            if not (.013 < w < .092 and .038 < l < .13 and w/l>.14):
                continue
            center = np.array([x,y,table+.5*height])
            if oven is not None and oven.inside(center,.012):
                continue
            shape = min(1.,area/(cv2.contourArea(corners)+1.))
            evidence = 2*shape + min(1.,sig[:5].sum()*2) - abs(l-.084)/.022
            # Red print on the pale yellow cookie carton, dark cocoa print on
            # pudding. The narrow butter carton is a competing hypothesis.
            scores = evidence + np.array([
                6*min(yellow,.32)+3*min(red,.22)-abs(w-.061)/.014,
                3*min(brown,.62)+6*min(red,.23)-5*yellow-3*tan-abs(w-.050)/.014,
                2*yellow+white+4*tan+3*blue-abs(w-.033)/.012])
            short = np.array([np.cos(np.deg2rad(ang)),np.sin(np.deg2rad(ang)),0.])
            items.append(Box(center,short,w,l,height,scores,sig))
    return items


def select(items, role, prior=None):
    if not items:
        return None
    def rank(b):
        s = b.scores
        score = s[role]+.45*(s[role]-max(np.delete(s,role)))
        if prior is not None:
            score += 2*np.exp(-np.linalg.norm(b.center-prior.center)/.06) - np.linalg.norm(b.signature-prior.signature)
        return score
    return max(items,key=rank)


def seated(cam, oven, role, prior_seats):
    # Look for the actual package on the recessed tray after withdrawal.
    # The front view is almost tangent to the opening and cannot see its floor.
    rgb = cam.rgb
    hue,sat,val = cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
    warm = (sat>72)&(val>32)&((hue<38)|(hue>170))
    mask = cv2.morphologyEx(warm.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    items = []
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h = cv2.boundingRect(c)
        if w*h<.0018*mask.size:
            continue
        point = intersect_horizontal_plane(cam,x+w/2,y+h/2,oven.base[2]+.17*oven.height)
        if point is None or not oven.inside(point) or (point-oven.mouth)@oven.axis<.024:
            continue
        if any(np.linalg.norm(flat(point-prev))<.048 for _,prev in prior_seats):
            continue
        _,yellow,red,_,brown,_ = appearance(rgb[y:y+h,x:x+w])
        evidence = (yellow+red) if role==0 else (brown+red-yellow)
        if evidence>.08:
            items.append((evidence*w*h,point))
    if items:
        return max(items,key=lambda item:item[0])[1]
    return None


def visible(cam, p, signature, radius=.045):
    uv,depth = project_points(cam,np.array([p,p+radius*UP,p+[radius,0,0],p+[0,radius,0]]))
    if depth[0]<=0:
        return False
    x,y = np.round(uv[0]).astype(int)
    r = int(np.max(np.linalg.norm(uv[1:]-uv[0],axis=1)))
    h,w = cam.rgb.shape[:2]
    if x+r<0 or y+r<0 or x-r>=w or y-r>=h or r<2:
        return False
    patch = cam.rgb[max(0,y-r):y+r,max(0,x-r):x+r]
    sig = appearance(patch)
    return np.minimum(sig[:5],signature[:5]).sum() > max(.025,.13*signature[:5].sum())
