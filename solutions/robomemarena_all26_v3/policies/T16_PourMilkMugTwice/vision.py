"""Calibrated silhouettes of the carton, circular cup lip and divided rack."""
from dataclasses import dataclass
import cv2
import numpy as np
from poliact.perception.rgb_geometry import pixel_rays, project_points, triangulate_point


@dataclass
class Target:
    xy: np.ndarray
    yaw: float
    score: float
    size: tuple
    height: float
    uv: object = None

    def bays(self):
        divider = np.array([np.cos(self.yaw), np.sin(self.yaw)])
        return [self.xy + sign*.25*self.size[0]*divider for sign in (-1, 1)]


def colors(rgb):
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    red = ((h < 14) | (h > 169)) & (s > 82) & (v > 37)
    orange = (h >= 3) & (h < 14) & (s > 94) & (v > 54)
    neutral = (s < 31) & (v > 15)
    return red, orange, neutral


def plane(cam, uv, z):
    origin, rays = pixel_rays(cam, np.asarray(uv, float).reshape(-1, 2)+.5)
    return (origin + rays*((z-origin[2])/np.minimum(rays[:, 2:3], -.05)))[:, :2]


def box(pts):
    center, (w, h), angle = cv2.minAreaRect(np.ascontiguousarray(pts, np.float32))
    yaw = np.deg2rad(angle) + (np.pi/2 if h > w else 0)
    return np.array(center), yaw % np.pi, (max(w,h), min(w,h))


def contours(mask, close=0):
    b = mask.astype('uint8')
    if close:
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((close,close),'uint8'))
    for c in cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(c) > 36:
            yield c


def rims(camera, floor, red, neutral):
    # The pale rim and the low-chroma interior form one ellipse. Use the
    # red material adjacent to it for identification only, excluding the handle.
    for c in contours(neutral):
        x, y, w, h = cv2.boundingRect(c)
        if min(w,h) < 8 or max(w,h) > min(w,h)*1.9:
            continue
        area = cv2.contourArea(c)
        uv, axes, angle = cv2.fitEllipse(c)
        ratio = area/max(1, .25*np.pi*axes[0]*axes[1])
        if not (.78 < ratio < 1.18):
            continue
        pad = max(4, int(.55 * max(w,h)))
        surround = red[max(0,y-pad):y+h+pad, max(0,x-pad):x+w+pad]
        if surround.sum() < area*.018:
            continue
        pts = plane(camera, c, floor+.13)
        xy, _, size = box(pts)
        length, width = size
        if not (.058 < width < .132 and length < .15):
            continue
        fit = abs(width-.088)/.035 + abs(length-width)/.022 + 4*abs(1-ratio)
        yield Target(xy, 0., np.exp(-fit), size, .13, np.array(uv)+.5)


def cartons(cam, floor, wrist, red, orange):
    # Two faces of the gable carry the same warm label. Fill the breaks
    # created by its white printing and favor near-axial wrist views.
    scale = cam.intrinsics[0,0]/max(.08, cam.camera_to_world[2,3]-floor-.11)
    kernel = 2*int(np.clip(round(.0035*scale),1,9))+1
    for c in contours(red, kernel):
        x, y, w, h = cv2.boundingRect(c)
        warmth = orange[y:y+h, x:x+w].mean()
        if warmth < .025 or min(w,h) < 6:
            continue
        if wrist:
            z = .111
            xy, yaw, size = box(plane(cam, c, floor+z))
            length, width = size
            if not (.023 < width < .083 and length < .155):
                continue
            fit = abs(length-.055)/.044 + abs(width-.051)/.027
            fit += 2.8*np.linalg.norm(xy-cam.camera_to_world[:2,3])
            fill = cv2.contourArea(c)/max(1,cv2.contourArea(cv2.convexHull(c)))
            fit += 2*(1-fill)
        else:
            z = .135
            xy = plane(cam, [(x+(w-1)/2, y-.11*h)], floor+z)[0]
            width = w*np.linalg.norm(cam.camera_to_world[:,3][:2]-xy)/cam.intrinsics[0,0]
            if not (.021 < width < .082 and .72 < h/w < 3.2):
                continue
            yaw, size = 0., (width, width)
            fit = abs(width-.048)/.026 + abs(h/w-1.5)*.5 + .9
        score = np.exp(-fit)*min(1.,warmth/.24)
        yield Target(xy, yaw, score, size, z)


def racks(cam, floor, wrist, neutral):
    # The upper lip is silver even where the dark bays merge into the
    # silhouette. In the oblique front view the base lies below the lip.
    for c in contours(neutral, 3):
        x,y,w,h = cv2.boundingRect(c)
        if cv2.contourArea(c) < 400 or min(w,h) < 16:
            continue
        if w > .91*cam.rgb.shape[1] or h > .91*cam.rgb.shape[0]:
            continue
        pts = plane(cam,c,floor+.135)
        if wrist:
            xy,yaw,size = box(pts)
        else:
            # Estimate the far edge from the uppermost strip. Translate
            # half a bay depth toward the camera in the support plane.
            top = pts[c[:,0,1] <= y+max(2,.05*h)]
            if len(top) < 4:
                continue
            axis = np.linalg.svd(top-top.mean(axis=0), full_matrices=False)[2][0]
            normal = np.array([-axis[1],axis[0]])
            if normal @ (cam.camera_to_world[:2,3]-top.mean(axis=0)) < 0:
                normal = -normal
            span = np.ptp(top @ axis)
            if span < .135:
                continue
            xy = axis*np.mean([min(top@axis),max(top@axis)]) + normal*(min(top@normal)+.105)
            yaw = np.arctan2(axis[1],axis[0])
            size = (span, np.ptp(pts@normal))
        length, depth = size
        if not (.15 < length < .36 and .12 < depth < .46):
            continue
        fit = abs(length-.237)/.065 + abs(depth-(.211 if wrist else .336))/.10
        yield Target(xy,yaw,np.exp(-fit),size,.135)


def candidates(camera, center, floor, wrist, kind):
    red, orange, neutral = colors(camera.rgb)
    if kind == 'mug':
        items = rims(camera, floor, red, neutral)
    elif kind == 'milk':
        items = cartons(camera, floor, wrist, red, orange)
    else:
        items = racks(camera, floor, wrist, neutral)
    return [p for p in items if np.linalg.norm(p.xy-center) < .76]


def select(pool, near=None, spread=.05):
    if near is not None:
        pool = [p for p in pool if np.linalg.norm(p.xy-near) < .085]
    if not pool:
        return None
    pts = np.stack([p.xy for p in pool])
    scores = np.array([p.score for p in pool])
    if near is not None:
        scores *= np.exp(-np.linalg.norm(pts-near, axis=1)/spread)
    distances = np.linalg.norm(pts[:,None,:]-pts, axis=2)
    votes = np.exp(-.5*(distances/spread)**2) @ scores
    return pool[int(np.argmax(scores*(votes+.1)))]


def surface_height(views, prior):
    """Triangulate the cup mouth from front and hand views."""
    heights = []
    circles = [(cam,wrist,select(list(rims(cam,prior,*colors(cam.rgb)[::2])))) for cam,wrist in views]
    for front,wrist,a in circles:
        if wrist or a is None:
            continue
        for other,hand,b in circles:
            if not hand or b is None or np.linalg.norm(a.xy-b.xy) > .09:
                continue
            xyz, error, _ = triangulate_point([front,other],[a.uv,b.uv])
            if error < .008 and abs(xyz[2]-.13-prior) < .065:
                heights.append(xyz[2]-.13)
    return float(np.median(heights)) if heights else prior


def survey(views, center, floor):
    return {kind: select([p for cam,wrist in views for p in candidates(cam,center,floor,wrist,kind)])
            for kind in ('mug','milk','rack')}


def carton_visible(cam, xyz, radius=.041):
    uv, depth = project_points(cam, np.array([xyz]))
    if depth[0] <= 0:
        return False
    u, v = np.rint(uv[0]).astype(int)
    r = int(radius*cam.intrinsics[0,0]/depth[0])
    crop = cam.rgb[max(0,v-r):max(0,v+r+1),max(0,u-r):max(0,u+r+1)]
    if crop.size == 0:
        return False
    red, orange, _ = colors(crop)
    return bool(orange.mean() > .012 or red.mean() > .053)
