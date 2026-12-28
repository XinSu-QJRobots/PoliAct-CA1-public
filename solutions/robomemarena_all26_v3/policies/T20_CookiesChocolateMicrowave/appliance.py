"""Fit a rigid appliance to its projected silhouette, then refine its bar in wrist views."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares
from .vision import UP, unit, plane, project, warp


@dataclass
class Oven:
    base: np.ndarray
    right: np.ndarray
    axis: np.ndarray
    width: float
    height: float
    handle_x: float
    handle_z: float
    protrusion: float
    angle: float = 0.

    @property
    def side(self):
        return 1 if self.handle_x >= 0 else -1

    @property
    def mouth(self):
        return self.base - self.side*.09*self.width*self.right

    def door(self, angle):
        s = self.side
        u = np.cos(angle)*self.right-s*np.sin(angle)*self.axis
        v = np.cos(angle)*self.axis+s*np.sin(angle)*self.right
        hinge = self.base - s*.46*self.width*self.right+.024*self.width*self.axis
        xyz = hinge + (self.handle_x+s*.46*self.width)*u-(self.protrusion+.024*self.width)*v+self.handle_z*UP
        return xyz, u, v

    def inside(self, p, margin=0.):
        d = p-self.mouth
        return abs(d@self.right) < .39*self.width + margin and -margin < d@self.axis < self.width*.8+margin


def basis(yaw):
    u = np.array([np.cos(yaw),np.sin(yaw),0.])
    return u,np.cross(UP,u)


def fit(cam, contour, table):
    # Match directional extents of a projected cuboid to the dark body hull.
    # The metric size priors set scale only weakly, translation and yaw are free.
    hull = cv2.convexHull(contour)[:,0,:].astype(float)+.5
    phi = np.arange(48)*np.pi/24
    support = np.stack([np.cos(phi),np.sin(phi)])
    limits = np.max(hull@support,axis=0)+.5
    middle = (hull.min(0)+hull.max(0))*.5
    center = plane(cam,[middle],table+.094)[0]
    size = np.array([.35,.226,.186])
    signs = np.array([[a,b,c] for a in (-.5,.5) for b in (-.5,.5) for c in (0.,1.)])
    def residual(params):
        x,y,yaw,w,d,h = params
        u,v = basis(yaw)
        corners = np.array([x,y,table]) + (signs*[w,d,h])@np.stack((u,v,UP))
        pred = np.max(project(cam,corners)@support,axis=0)
        return np.r_[pred-limits,(params[3:]-size)/[.008,.006,.005]]
    fits = [least_squares(residual,np.r_[center[:2],a,size],loss='soft_l1',f_scale=1.4,max_nfev=32) for a in np.arange(4)*np.pi/4]
    result = min(fits,key=lambda r:r.cost)
    x,y,a,w,d,h = result.x
    if result.cost>400 or not (.255<w<.46 and .123<h<.26 and .152<d<.32):
        return None
    return result.cost,np.array([x,y,table]),a,w,d,h


def bar_response(cam, oven, angle, prior=.0):
    # A silver cylindrical bar has two long contrast edges. Evaluate both
    # polarities because steeply viewed sides can be in shadow.
    center,u,v = oven.door(angle)
    width,h = .34*oven.width,.50*oven.height
    patch = warp(cam,center-.5*width*u-.5*h*UP,u,UP,width,h,950)
    if patch is None:
        return 0.,0.
    g = cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY).astype(float)
    g = cv2.GaussianBlur(g,(5,3),1.3)
    best = (0.,0.)
    for radius in (10,14,18):
        if g.shape[1] <= 2*radius:
            continue
        a,b,c = g[:,:-2*radius],g[:,radius:-radius],g[:,2*radius:]
        contrast = np.maximum(np.minimum(b-a,b-c),np.minimum(a-b,c-b))
        offset = (np.arange(b.shape[1])+radius+.5)/950-width*.5
        score = np.percentile(contrast,33,axis=0)*np.exp(-.5*(offset/.022)**2)
        i = np.argmax(score)
        best = max(best,(float(score[i]),float(offset[i])))
    return best


def find_oven(cam, table):
    rgb = cam.rgb
    mask = (np.max(rgb,axis=2)<86)&(np.ptp(rgb,axis=2)<11)
    best = None
    for c in cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h = cv2.boundingRect(c)
        if min(x,y)<2 or x+w>=mask.shape[1]-1 or y+h>=mask.shape[0]-1:
            continue
        if not .009*mask.size<cv2.contourArea(c)<.35*mask.size or not .49<w/h<2.5:
            continue
        result = fit(cam,c,table)
        if result is None:
            continue
        cost,center,yaw,width,depth,height = result
        for direction in (yaw,yaw+np.pi):
            u,v = basis(direction)
            base = center-.5*depth*v
            toward = unit(base-cam.camera_to_world[:3,3])@v
            for s in (1,-1):
                o = Oven(base,u,v,width,height,s*.205*width,.54*height,.115*width)
                contrast,dx = bar_response(cam,o,0.)
                score = -cost/20 + min(2.,contrast/15) + 2*toward
                if best is None or best[0]<score:
                    best = score,o
    return best


def refine_handle(oven, cams, angle):
    p,u,v = oven.door(angle)
    offsets = [bar_response(c,oven,angle) for c in cams]
    good = [x for weight,x in offsets if weight>3.]
    if good:
        return p + u*np.clip(np.median(good),-.028,.028)
    return p
