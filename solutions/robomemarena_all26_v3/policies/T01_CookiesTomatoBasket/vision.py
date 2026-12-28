"""Calibrated tabletop perception. Coordinates refer to the visible top of each item."""
from dataclasses import dataclass, replace
import cv2
import numpy as np
from poliact.perception.rgb_geometry import (pixel_rays, project_points, triangulate_views_robust,
                                             intersect_horizontal_plane)

# Metric size priors from calibrated views of the grocery packages and fabric rim.
HEIGHT = {'cookies':.017, 'sauce':.074, 'basket':.135}
FOOTPRINT = {'cookies':(.083,.060), 'sauce':(.065,.065), 'basket':(.17,.16)}


@dataclass
class Target:
    kind: str
    xyz: np.ndarray
    axis: np.ndarray
    size: np.ndarray
    score: float
    uv: np.ndarray = None
    tipped: bool = False


def distance(p,q):
    return float(np.linalg.norm(np.asarray(p)[:2]-np.asarray(q)[:2]))


def plane_xy(cam,uv,z):
    origin, rays = pixel_rays(cam,np.asarray(uv).reshape(-1,2))
    t = (z-origin[2])/np.minimum(-1e-5,rays[:,2])
    return origin[:2]+t[:,None]*rays[:,:2]


def centre(cam,z):
    h,w = cam.rgb.shape[:2]
    p = intersect_horizontal_plane(cam,w/2,h/2,z)
    return None if p is None else p[:2]


def colour_masks(rgb):
    h,s,v = cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
    # Red border plus the golden biscuit illustration, brushed metal lid, white linen liner.
    warm = ((h<34)|(h>165)) & (s>96) & (v>50)
    metal = (h>91)&(h<128)&(s>16)&(s<115)&(v>36)&(v<160)
    white = np.percentile(v[::3,::3],99.8)
    linen = (s<19)&(v>max(106,.704*white))
    green = (h>39)&(h<79)&(s>85)&(v>24)
    return {'cookies':warm, 'sauce':metal, 'basket':linen, 'green':green}


def rectangle(points):
    box = cv2.boxPoints(cv2.minAreaRect(np.float32(points)))
    edges = np.diff(box,axis=0)[:2]
    sizes = np.linalg.norm(edges,axis=1)
    k = int(np.argmax(sizes))
    return box.mean(0), edges[k]/max(sizes[k],1e-6), np.sort(sizes)[::-1]


def detect(cam,table,wrist,only=None):
    layers = colour_masks(cam.rgb)
    h,w = cam.rgb.shape[:2]
    out = []
    for kind,dims in FOOTPRINT.items():
        if only and only!=kind:
            continue
        z = table+HEIGHT[kind]
        scale = cam.intrinsics[0,0]/max(.10,cam.camera_to_world[2,3]-z)
        k = int(np.clip(round(.012*scale),3,28)) if kind=='cookies' else (3 if not wrist else 5)
        mask = layers[kind]
        if wrist and kind=='sauce':
            # The label, rather than the lid, faces up when a can rolls onto its side.
            mask = mask | layers['green']
        binary = cv2.morphologyEx(np.uint8(mask),cv2.MORPH_CLOSE,np.ones((2*k+1,2*k+1),np.uint8))
        contours = cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in contours:
            if cv2.contourArea(c)<max(10,.00012*w*h):
                continue
            x,y,bw,bh = cv2.boundingRect(c)
            if bw>.88*w or bh>.88*h:
                continue
            xy = plane_xy(cam,c,z)
            mid,axis,size = rectangle(xy)
            ratios = size/dims
            if min(ratios)<.42 or max(ratios)>1.55:
                continue
            fill = cv2.contourArea(np.float32(xy))/np.prod(size)
            if fill < .21:
                continue
            roi = np.s_[y:y+bh,x:x+bw]
            tipped = False
            if kind=='cookies':
                if layers['green'][roi].mean()>.043 or layers['sauce'][roi].mean()>.20:
                    continue
                # Require both the colourful package and a reasonably rectangular outline.
                if mask[roi].mean()<.17:
                    continue
            elif kind=='sauce':
                tipped = layers['green'][roi].sum()>layers['sauce'][roi].sum()
                if not tipped and (fill<.40 or layers['sauce'][roi].mean()<.245):
                    continue
            else:
                if min(ratios)<.70 or max(ratios)>1.32 or layers['basket'][roi].mean()<.115:
                    continue
            fit = np.exp(-np.abs(np.log(ratios)).sum()*2.6)
            quality = fit*min(1.,fill/.65)*(2.5 if wrist else 1.)
            if x<2 or y<2 or x+bw>w-2 or y+bh>h-2:
                quality *= .23
            xyz = np.r_[mid,z].astype(float)
            uv = project_points(cam,xyz[None,:])[0][0]
            out.append(Target(kind,xyz,axis,size,float(quality),uv,tipped))
    return sorted(out,key=lambda t:-t.score)


def candidates(objects,kind,near=None):
    matches = [t for t in objects if t.kind==kind]
    return sorted(matches,key=lambda t:-t.score/(1 if near is None else 1+(distance(t.xyz,near)/.048)**2))


def groups(views,table):
    raw = [(c,w,t) for c,w in views for t in detect(c,table,w)]
    while raw:
        _,_,best = max(raw,key=lambda a:a[2].score)
        threshold = .09 if best.kind=='basket' else .055
        group,rest = [],[]
        for item in raw:
            t = item[2]
            (group if t.kind==best.kind and distance(t.xyz,best.xyz)<threshold else rest).append(item)
        raw = rest
        yield best,group


def stereo(group):
    rays = {}
    for cam,wrist,t in sorted(group,key=lambda r:r[2].score):
        if t.score>.065:
            rays[id(cam)] = cam,t.uv
    if len(rays)<2:
        return None
    cameras,uvs = zip(*rays.values())
    try:
        p,err,_,_ = triangulate_views_robust(cameras,uvs,max_reproj_px=8.,min_parallax_deg=6.)
        if err<.007:
            return np.asarray(p)
    except (ValueError,RuntimeError,np.linalg.LinAlgError):
        pass
    return None


def support_height(views,prior):
    """Triangulate package tops using displaced wrist views and subtract package thickness."""
    heights = []
    for best,group in groups(views,prior):
        if best.kind=='basket' or best.tipped:
            continue
        pos = stereo([r for r in group if r[1]])
        if pos is None:
            pos = stereo(group)
        if pos is not None:
            z = pos[2]-HEIGHT[best.kind]
            if abs(z-prior)<.09 and distance(pos,best.xyz)<.05:
                heights.append(z)
    return float(np.median(heights)) if heights else prior


def fuse(views,table):
    out = []
    for best,group in groups(views,table):
        loc = stereo(group)
        if loc is None or abs(loc[2]-best.xyz[2])>.035 or distance(loc,best.xyz)>.044:
            loc = best.xyz
        if best.kind!='basket' and any(w for _,w,_ in group):
            # Wrist top outlines are less biased than side views of the package.
            loc = best.xyz
        out.append(replace(best,xyz=loc,score=best.score*(1+.45*(len(group)-1))))
    return sorted(out,key=lambda t:-t.score)


def visible_near(cam,kind,xyz,radius):
    uv,d = project_points(cam,np.asarray(xyz)[None,:])
    if d[0]<=.001:
        return False
    u,v = np.round(uv[0]).astype(int)
    r = int(max(3,radius*cam.intrinsics[0,0]/d[0]))
    h,w = cam.rgb.shape[:2]
    if u+r<0 or u-r>=w or v+r<0 or v-r>=h:
        return False
    patch = cam.rgb[max(0,v-r):v+r+1,max(0,u-r):u+r+1]
    masks = colour_masks(patch)
    mask = masks[kind] if kind=='cookies' else masks[kind]|masks['green']
    return np.count_nonzero(mask)>=max(12,.045*r*r)
