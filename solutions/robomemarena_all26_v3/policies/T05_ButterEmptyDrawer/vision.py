"""Metric estimates from calibrated views of the chest and printed packages."""
from dataclasses import dataclass
import cv2
import numpy as np
from poliact.perception.rgb_geometry import project_points, pixel_rays, triangulate_point

UP = np.array([0., 0., 1.])


def hsv(cam):
    return cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2HSV)


def sample(cam, xyz, img=None):
    """Sample a world patch. Keep missing pixels separate from black ones."""
    if img is None:
        img = cam.rgb
    uv, dep = project_points(cam, np.asarray(xyz).reshape(-1, 3))
    u, v = np.rint(uv).astype(int).T
    h, w = img.shape[:2]
    ok = (dep.reshape(-1) > 0) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
    return img[np.clip(v, 0, h-1), np.clip(u, 0, w-1)], ok


def components(mask, area):
    n, labels, stats, cent = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    for i in np.argsort(-stats[:,4]):
        if i and stats[i,4]>=area:
            yield stats[i], cent[i], labels==i


def points(cam, mask, z):
    y, x = np.nonzero(mask)
    origin, rays = pixel_rays(cam,np.column_stack((x+.5,y+.5)))
    return origin + rays*((z-origin[2])/rays[:,2:3])


@dataclass
class Cabinet:
    roof: np.ndarray
    out: np.ndarray
    depth: float = .196
    width: float = .265
    height: float = .300
    pull: float = .167
    projection: float = .021
    pitch: float = .0715
    inset: float = .034

    @property
    def side(self):
        return np.cross(UP, self.out)

    @property
    def table(self):
        return self.roof[2] - self.height

    def handle(self, i, travel=0.):
        return self.roof + (self.depth/2+self.projection+travel)*self.out - (self.inset+i*self.pitch)*UP

    def inside(self, i, travel):
        return self.handle(i, travel) - (self.projection + travel/2)*self.out


def locate(cam, z, home):
    """Rectify horizontal panels and score the long edges for a stack of pulls."""
    h,s,v = cv2.split(hsv(cam))
    best = None
    for low in (34,39,30):
        brown = (h>=4)&(h<=26)&(s>30)&(s<112)&(v>=low)&(v<67)
        panel = cv2.morphologyEx(brown.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        for (_,_,_,_,area),center,mask in components(panel,panel.size*.003):
            cloud = points(cam,mask,z)[:,:2].astype('float32')
            rect = cv2.minAreaRect(cloud)
            a,b = sorted(rect[1])
            if not (.135<a<.24 and .205<b<.33):
                continue
            fill = cv2.contourArea(cv2.convexHull(cloud))/(a*b)
            corners = cv2.boxPoints(rect)
            edges = np.diff(corners,axis=0)[:2]
            normal = np.r_[edges[np.argmin(np.linalg.norm(edges,axis=1))]/a,0.]
            roof = np.r_[rect[0],z]
            for out in (normal,-normal):
                box = Cabinet(roof, out)
                handles = np.array([box.handle(i) for i in range(3)])
                rod = handles[:,None,None,:]+np.linspace(-.038,.038,22)[None,:,None,None]*box.side
                rod = rod + np.linspace(-.012,.012,10)[None,None,:,None]*UP
                val,ok=sample(cam,rod)
                metal = (np.ptp(val,axis=1)<6)&(val[:,0]>22)&(val[:,0]<140)&ok
                score = fill-5*(abs(a-box.depth)+abs(b-box.width)) + metal.mean() + .3*(home-roof)@out
                if best is None or score>best[0]:
                    best = score,box
    return best[1] if best else None


def refine(cam, box):
    """Rectify neutral metal against dark drawer fronts for vertical servoing."""
    y = np.linspace(-.031,.031,35)
    z = np.linspace(-.032,.032,65)
    rod = box.side*y[None,:,None]+UP*z[:,None,None]
    rgb = cam.rgb
    metal = ((np.ptp(rgb,axis=2)<5)&(rgb[...,0]>36)&(rgb[...,0]<157)).astype('uint8')
    shifts = []
    for i in range(3):
        val,ok = sample(cam,rod+box.handle(i)+box.out*.005,metal)
        row = (ok*val).reshape(len(z),-1).mean(1)
        occupied = row>.55
        if 5<=occupied.sum()<=26:
            shifts.append((i,z[occupied].mean()))
    if shifts:
        box.inset -= np.median([s for i,s in shifts])
    return shifts


def extension(cam, box, i):
    # Follow the exposed upper lip to the transition from dark wood to table.
    x = np.arange(.018,box.depth+.045,.003)
    y = np.linspace(-.38,.38,50)*box.width
    p = box.handle(i)-box.out*box.projection+UP*.030
    xyz = p + x[:,None,None]*box.out + y[None,:,None]*box.side
    val,ok = sample(cam,xyz)
    dark = ((val.max(1)<100)&ok).reshape(len(x),-1).mean(1)
    if ok.mean()<.6:
        return None
    return float(max(x[dark>.58],default=0.)) if np.any((x>.07)&(dark>.58)) else 0.


def interior(cam, box, i, travel):
    # Sample the floor between the front wall and the closed drawers above it.
    x, y = np.meshgrid(np.linspace(-.32*travel,.36*travel,52), np.linspace(-.41,.41,72)*box.width)
    points = box.inside(i, travel) + box.side*y[...,None] + box.out*x[...,None] - .010*UP
    pixels, ok = sample(cam, points, hsv(cam))
    h,s,v = pixels.T
    foreign = (v > 94) | ((s>85)&(v>50)&(h>35))
    return float((foreign & ok).sum()/max(1,ok.sum())) if ok.any() else None, float(ok.mean())


def choose(occupancy):
    # Break ties among clear empty observations by accessibility.
    return min(occupancy, key=lambda i: (max(.012,occupancy[i]),i))


def ink(cam):
    h,s,v = cv2.split(hsv(cam))
    return ((h<21)|(h>=172))&(s>118)&(v>61)


def packages(cam):
    """The entire low box contrasts with the light desk. Check for the orange print."""
    h,s,v = cv2.split(hsv(cam))
    desk_threshold = min(130, .76 * np.percentile(v, 80))
    dark = (v<desk_threshold)|(s>99)|((h>90)&(h<140)&(s>42))
    mask = cv2.morphologyEx(dark.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    orange = ink(cam)
    blue = (h>92)&(h<137)&(s>52)&(v>65)
    for (x,y,w,l,n),uv,blob in components(mask,55):
        if n>mask.size*.12 or n<.32*w*l or (orange&blob).sum()<.08*n:
            continue
        yield uv+.5,blob,float((blue&blob).sum()/n)


def package_pose(rect, table, error):
    edges = np.diff(cv2.boxPoints(rect),axis=0)[:2]
    lengths = np.linalg.norm(edges,axis=1)
    axis = edges[np.argmax(lengths)] / max(lengths)
    return error, np.r_[rect[0],table+.015], np.r_[axis,0.]


def triangulate_package(front, wrist):
    """Return both the support height and the pose of the matched label."""
    fobs = list(packages(front))
    candidates=[]
    for uv,mask,bl in packages(wrist):
        for other,_,_ in fobs:
            p,err,px = triangulate_point([front,wrist],[other,uv])
            if err > .009 or px>7 or p[2]>=wrist.camera_to_world[2,3]-.12:
                continue
            cloud = points(wrist,mask,p[2])[:,:2].astype('float32')
            rect = cv2.minAreaRect(cloud)
            a,b = sorted(rect[1])
            if .026<a<.067 and .055<b<.11:
                error = err+abs(a-.043)+abs(b-.078)-min(.01,bl*.2)
                table = p[2]-.027
                candidates.append((table,package_pose(rect,table,error)))
    return min(candidates,key=lambda c:c[1][0],default=None)


def butter(cam, box, near=None):
    candidates = []
    z = box.table + .028
    for uv,mask,blue in packages(cam):
        cloud = points(cam,mask,z)[:,:2].astype('float32')
        rect = cv2.minAreaRect(cloud)
        small,long = sorted(rect[1])
        if not (.02<small<.075 and .042<long<.14):
            continue
        err = abs(small-.043)+abs(long-.078)-min(.012,blue*.25)
        if near is not None:
            err += 1.6*np.linalg.norm(np.asarray(rect[0])-near[:2])
        candidates.append(package_pose(rect,box.table,err))
    return min(candidates, key=lambda c:c[0]) if candidates else None


def printed_at(cam, point, radius=.047):
    uv, dep = project_points(cam, np.atleast_2d(point))
    r = max(2,int(radius*cam.intrinsics[0,0]/max(float(dep[0]),.01)))
    x,y = np.rint(uv[0]).astype(int)
    patch = ink(cam)[max(0,y-r):max(0,y+r),max(0,x-r):max(0,x+r)]
    return patch.sum() > max(8, .025*r*r)
