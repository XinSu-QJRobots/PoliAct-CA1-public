"""Estimate the cabinet frame and measure motion along the drawer slide."""
from dataclasses import dataclass
import numpy as np
import cv2
from .vision import UP, length, xyunit, on_plane, project_points, pixel


@dataclass
class Drawer:
    closed: np.ndarray
    outward: np.ndarray
    pitch: float
    travel: float = 0.
    lateral: float = 0.

    @property
    def side(self):
        return np.cross(UP,self.outward)

    @property
    def handle(self):
        return self.closed + self.outward*self.travel

    def slot(self, sign):
        # Center between the inner face of the lip and the upper pull.
        # The round pull projects beyond the face. Keep a little extra
        # clearance from it for the thicker pudding carton.
        setback = .5*(self.travel+.041) - (.008 if sign<0 else .003)
        return self.handle - self.outward*setback + (self.lateral+sign*.038)*self.side

    def refine_center(self, cam, grasp_height):
        """Resolve perspective bias from the now isolated middle handle.

        The side view provides accurate travel, but the transverse center
        is much better conditioned looking down the extended slide.
        """
        mask = (metal(cam)>.70).astype('uint8')
        contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        matches = []
        for c in contours:
            if cv2.contourArea(c)<40:
                continue
            xyz = on_plane(cam,c[:,0]+.5,grasp_height)-self.handle
            along,across = xyz@self.outward,xyz@self.side
            if not (.065<np.ptp(across)<.113 and .012<np.ptp(along)<.055):
                continue
            depth = np.percentile(along,75)
            center = .5*(across.min()+across.max())
            if abs(center)<.035 and abs(depth)<.024:
                matches.append((abs(depth)+abs(np.ptp(across)-.088),center))
        if matches:
            self.lateral = float(min(matches)[1])


def metal(cam):
    rgb = cam.rgb.astype(np.float32)
    gray = (np.ptp(rgb,axis=2)<4.5)&(rgb[:,:,0]>26)&(rgb[:,:,0]<117)
    return cv2.GaussianBlur(gray.astype('float32'), (5,5),.9)


def responses(cam, mask, centers, side):
    """Average gray metal evidence along proposed horizontal bar segments."""
    pts = centers.reshape(-1,1,3)+np.linspace(-.036,.036,21)[None,:,None]*side
    uv = project_points(cam,pts.reshape(-1,3))[0].reshape(-1,21,2)
    val = cv2.remap(mask,(uv-.5).astype('float32'),None,cv2.INTER_LINEAR)
    return val.mean(1).reshape(centers.shape[:-1])


def roofs(cam, z):
    """Rectify the dark walnut top using its measured material and aspect ratio."""
    r,g,b = cam.rgb.astype(float).transpose(2,0,1)
    for cutoff in (38,34,44):
        top = (b>.66*r)&(b<.86*r)&(r>=cutoff)&(r<78)&(g>b)&(r>g)
        top = cv2.morphologyEx(top.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        contours,_ = cv2.findContours(top,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c)<.001*r.size:
                continue
            cloud = on_plane(cam,c[:,0].astype(float)+.5,z)[:,:2]
            if not np.isfinite(cloud).all():
                continue
            rect = cv2.minAreaRect(cloud.astype('float32'))
            corners = cv2.boxPoints(rect)
            edges = np.roll(corners,-1,axis=0)-corners
            sizes = length(edges,axis=1)
            w,l = sizes.min(),sizes.max()
            if not (.13<w<.24 and .195<l<.325):
                continue
            axis = xyunit(edges[sizes.argmax()])
            center = np.r_[rect[0],z]
            # Trim the influence of anti-aliased edge pixels on the face angle.
            projected = (cloud-center[:2])@np.stack([axis[:2],np.cross(UP,axis)[:2]],axis=1)
            for j,dimension in enumerate([l,w]):
                along = projected[:,j]
                across = projected[:,1-j]
                trim = abs(along)<.43*dimension
                slopes=[]
                for sign in (-1,1):
                    take=trim & (across*sign>.38*(w if j==0 else l))
                    if take.sum()>7 and np.ptp(along[take])>.5*dimension:
                        slopes.append(np.polyfit(along[take],across[take],1)[0])
                if slopes:
                    axis = xyunit(axis+(-1)**j*np.median(slopes)*np.cross(UP,axis))
                    break
            quality = np.exp(-abs(l-.26)/.042-abs(w-.194)/.034)
            yield center,axis,w,quality


def cabinet(cam, table):
    mask = metal(cam)
    candidates = []
    for center, axis, width, quality in roofs(cam,table+.279):
        for sign in (-1,1):
            normal = sign*np.cross(UP,axis)
            nominal = center+(.5*width+.03)*normal-.113*UP
            # Optimize jointly over the three bars. Prefer the center of a
            # contiguous response plateau over a single bright end post.
            depth, dz, pitch = np.meshgrid(np.arange(-.014,.015,.002),np.arange(-.018,.019,.002),np.arange(.07,.086,.002))
            centers = nominal+depth[...,None]*normal+dz[...,None]*UP
            levels = centers[...,None,:]+pitch[...,None,None]*np.array([-1,0,1])[:,None]*UP
            scores = responses(cam,mask,levels,axis)
            likelihood = scores.mean(-1)+.5*scores.min(-1)-.09*((pitch-.076)/.009)**2
            likelihood -= .09*((depth/.013)**2+(dz/.017)**2)
            weights = np.exp(30*(likelihood-likelihood.max()))
            weights /= weights.sum()
            best = (centers*weights[...,None]).sum((0,1,2))
            d = Drawer(best,normal,float((pitch*weights).sum()))
            candidates.append((quality*(.1+likelihood.max()), d))
    return max(candidates,key=lambda pair:pair[0]) if candidates else (0.,None)


def slide(cam, drawer, hint):
    displacement = np.linspace(-.006,.235,242)
    line = drawer.closed+displacement[:,None]*drawer.outward
    response = responses(cam,metal(cam),line,drawer.side)
    # Reject uniformly gray background with matched flanking segments.
    for k in (-1,1):
        response -= .32*responses(cam,metal(cam),line+k*.019*UP,drawer.side)
    s = response-.86*np.abs(displacement-hint)
    if response.max()<.31:
        return None
    return max(0.,float(np.mean(displacement[s>s.max()-.035])))
