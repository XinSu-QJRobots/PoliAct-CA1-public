"""Metric, calibrated planar views and multiview fusion. Lengths in metres."""
from dataclasses import dataclass
from itertools import combinations
import cv2
import numpy as np
from poliact.perception.rgb_geometry import (intersect_horizontal_plane, project_points,
    triangulate_point)


@dataclass
class Target:
    kind: str
    xyz: np.ndarray
    strength: float
    angle: float = 0.
    span: float = 0.

    @property
    def xy(self):
        return self.xyz[:2]


def project(cam, xyz):
    return project_points(cam, np.atleast_2d(xyz))[0][0]


def under(cam, z):
    h, w = cam.rgb.shape[:2]
    return intersect_horizontal_plane(cam, w/2, h/2, z)


class Plane:
    """Rectify a local patch to one millimetre per pixel, axes along world x,y."""
    def __init__(self, cam, center, z, extent):
        self.z = z
        self.origin = np.asarray(center)[:2] - extent/2
        n = int(round(extent*1000))
        corners = np.float32([[0,0],[n,0],[n,n],[0,n]])
        xyz = np.column_stack((self.origin + .001*corners, np.full(4,z)))
        uv, _ = project_points(cam, xyz)
        H = cv2.getPerspectiveTransform(np.float32(uv), corners)
        self.rgb = cv2.warpPerspective(cam.rgb, H, (n,n))
        self.h, self.s, self.v = cv2.split(cv2.cvtColor(self.rgb, cv2.COLOR_RGB2HSV))
        self.valid = self.v>0

    def world(self, pixel):
        return np.r_[self.origin + np.asarray(pixel)*.001, self.z]


# Approximate heights of the printed faces and upper lip relative to the table
FEATURE = {'pan':.052,'butter':.030,'milk':.136}


def pigment(rgb, kind):
    h,s,v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    return ((h<29)|(h>172)) & (s>76) & (v>41)


def close(mask,n):
    return cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((n,n),np.uint8))


def contours(mask):
    return cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]


def rectangle(points):
    center,(w,h),angle = cv2.minAreaRect(points)
    return np.array(center),max(w,h),min(w,h),np.deg2rad(angle+(90 if h>w else 0))


def packages(view, kind, relaxed=False):
    # Both packages have red print. The butter has warm gold lettering,
    # while the raised milk gable has white lettering on saturated red.
    h,s,v = view.h,view.s,view.v
    red = ((h<29)|(h>172)) & (s>(56 if relaxed else 83)) & (v>55)
    gold = (h>=12)&(h<30)&(s>(70 if relaxed else 108))&(v>67)
    result = []
    for points in contours(close(red,7)):
        center, size, width, angle = rectangle(points)
        if not 14<size<165 or not 9<width<94:
            continue
        x,y,a,b = cv2.boundingRect(points)
        region = np.s_[y:y+b,x:x+a]
        count = red[region].sum()
        if count<130:
            continue
        warm = gold[region].sum()/count
        if kind == 'butter':
            color = min(1., warm/.18)
            if color<.16:
                continue
            shape = np.exp(-abs(np.log(size/51))-abs(np.log(width/38)))
        else:
            color = np.exp(-16*warm)
            if color<.06:
                continue
            shape = np.exp(-abs(np.log(size/57))-abs(np.log(width/45)))
        quality = color*shape*min(1.,count/870)
        result.append(Target(kind,view.world(center),float(quality),angle,size*.001))
    return result


def refine(cam, item, table):
    """Inspect the whole wrapper silhouette from directly above its label."""
    z = table+FEATURE[item.kind]
    view = Plane(cam,item.xy,z,.208)
    h,s,v = view.h,view.s,view.v
    # Estimate tabletop brightness around the package to follow exposure.
    wood = (h>8)&(h<26)&(s>18)&(s<76)&(v>63)
    light = np.median(v[wood]) if wood.sum()>1500 else 176.
    ink = ((h<29)|(h>170)) & (s>78)&(v>32)
    fg = (ink|(v<.75*light)|((h>63)&(h<149))|(s<21))&view.valid
    candidates = []
    for pts in contours(close(fg,5)):
        c, size, width, angle = rectangle(pts)
        if not 28<size<160 or not 20<width<91 or np.linalg.norm(c-104)>43:
            continue
        x,y,a,b = cv2.boundingRect(pts)
        if np.sum(ink[y:y+b,x:x+a])<150:
            continue
        expected = 78 if item.kind=='butter' else 55
        score = np.exp(-np.linalg.norm(c-104)/25 - abs(np.log(size/expected)))
        candidates.append(Target(item.kind,view.world(c),score,angle,size*.001))
    return max(candidates,key=lambda t:t.strength,default=None)


def basins(view):
    # Fill the open base before the distance transform, so that the handle
    # has little effect on the center. Verify a circular band at the rim.
    dark = close((view.v<103)&(view.s<108)&view.valid,7)
    filled = np.zeros_like(dark)
    cv2.drawContours(filled,contours(dark),-1,1,cv2.FILLED)
    dist = cv2.distanceTransform(filled,cv2.DIST_L2,5)
    result = []
    a = np.arange(72)*np.pi/36
    rays = np.stack([np.cos(a),np.sin(a)],axis=1)
    for _ in range(7):
        _,r,_,c = cv2.minMaxLoc(dist)
        if r<56:
            break
        cv2.circle(dist,c,int(max(r,90)),0,-1)
        if r>152:
            continue
        def sample(radius):
            x,y = np.rint(c+rays*radius).astype(int).T
            ok = (x>=0)&(x<dark.shape[1])&(y>=0)&(y<dark.shape[0])
            return np.where(ok,dark[y.clip(0,len(dark)-1),x.clip(0,len(dark)-1)],0).astype(bool)
        band = sample(.91*r)
        edges = band & ~sample(r+13)
        shape = edges.mean()*(.35+.65*(~sample(.47*r)).mean())
        if shape<.115:
            continue
        score = shape*np.exp(-abs(np.log(r/104)))
        result.append(Target('pan',view.world(c),float(score),span=r*.002))
    return result


def candidates(cam, center, z, kind, extent=.72, relaxed=False):
    view = Plane(cam, center, z, extent)
    return basins(view) if kind=='pan' else packages(view, kind, relaxed)


def fuse(groups, near=None, scale=.055):
    # Each view casts at most one vote for a hypothesized physical object.
    all_items = [t for group in groups for t in group]
    if not all_items:
        return None
    def neighbors(t):
        for group in groups:
            if group:
                def vote(a):
                    return a.strength*np.exp(-.5*(np.linalg.norm(a.xy-t.xy)/.031)**2)
                winner = max(group,key=vote)
                if vote(winner)>.00001:
                    yield winner,vote(winner)
    def quality(t):
        prior = 1 if near is None else np.exp(-.5*(np.linalg.norm(t.xy-near)/scale)**2)
        return sum(w for _,w in neighbors(t))*prior
    best = max(all_items,key=quality)
    items,weights = zip(*neighbors(best))
    pos = np.average([a.xyz for a in items],axis=0,weights=weights)
    angles = np.array([a.angle for a in items])
    angle = np.angle(np.sum(weights*np.exp(2j*angles)))/2
    return Target(best.kind,pos,float(quality(best)),angle,best.span)


def find(cams, origin, table, kind, near=None, relaxed=False):
    z = table+FEATURE[kind]
    focus = origin if near is None else near
    groups = [candidates(cam,focus,z,kind, .86 if near is None else .34,relaxed) for cam in cams]
    return fuse(groups,near)


def support(cams, origin, guess):
    """Estimate table elevation by intersecting rays to two physical landmarks."""
    levels = []
    for kind in ('pan','butter'):
        z = guess+FEATURE[kind]
        hits = []
        for cam in cams:
            items = candidates(cam,origin,z,kind,.86)
            if items:
                best = max(items,key=lambda t:t.strength)
                if best.strength>.26:
                    hits.append((cam,project(cam,best.xyz)))
        for (a,u),(b,v) in combinations(hits,2):
            if np.linalg.norm(a.camera_to_world[:3,3]-b.camera_to_world[:3,3])<.106:
                continue
            try:
                p,err,_ = triangulate_point([a,b],[u,v])
            except (ValueError,np.linalg.LinAlgError):
                continue
            if err<.009 and abs(p[2]-z)<.112:
                levels.append(p[2]-FEATURE[kind])
    return float(np.median(levels)) if levels else None
