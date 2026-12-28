"""Calibrated views of a dark hinged enclosure and two printed cartons."""
from dataclasses import dataclass
import cv2
import numpy as np
from poliact.perception.rgb_geometry import (intersect_horizontal_plane, project_points,
                                             pixel_ray, triangulate_rays)

UP = np.array([0., 0., 1.])
X = np.array([1., 0., 0.])
Y = np.array([0., 1., 0.])


def unit(v):
    return v / max(1e-9, np.linalg.norm(v))


def contours(mask, kernel=1):
    m = mask.astype('uint8')
    if kernel>1:
        m = cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((kernel,kernel),'uint8'))
    return cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]


def unpack(cam, uv, z):
    return intersect_horizontal_plane(cam, *uv, z)


def observe(cam, points):
    uv, depth = project_points(cam, np.array(points))
    x,y = np.rint(uv).astype(int).T
    h,w = cam.rgb.shape[:2]
    visible = (x>=0)&(x<w)&(y>=0)&(y<h)&(depth>.005)
    return cam.rgb[y.clip(0,h-1),x.clip(0,w-1)],visible


@dataclass
class Box:
    top: np.ndarray
    long: np.ndarray
    length: float
    breadth: float
    identity: int
    score: float
    cam: object
    uv: np.ndarray


def ink(rgb):
    r,g,b = cv2.split(rgb.astype(np.float32))
    red = (r>1.48*g)&(r>1.38*b)&(r>53)
    blue = (b>1.24*r)&(b>1.04*g)&(b>43)
    gold = (g>1.5*b)&(r>1.54*b)&(r>75)&(r<1.55*g)
    return red, blue, gold


def boxes(cam, z):
    """Rectify the printed top face, using the distinct ink palettes and sizes."""
    red,blue,gold = ink(cam.rgb)
    # Bridge gaps between the stripe and lettering in both image axes,
    # including non-square pixels in rescaled feeds.
    pitch = max(.08,cam.camera_to_world[2,3]-z)
    size = np.ceil(.009*np.diag(cam.intrinsics)[:2]/pitch).astype(int).clip(3,19)|1
    mask = cv2.morphologyEx((red|blue|gold).astype('uint8'),cv2.MORPH_CLOSE,
                            np.ones(tuple(size[::-1]),'uint8'))
    items = []
    for c in contours(mask):
        if cv2.contourArea(c)<36:
            continue
        x,y,w,h = cv2.boundingRect(c)
        if w*h>red.size*.32 or min(w,h)<6:
            continue
        region = np.zeros((h,w),np.uint8)
        cv2.drawContours(region,[c],-1,1,-1,offset=(-x,-y))
        r,b = [np.mean(m[y:y+h,x:x+w][region>0]) for m in (red,blue)]
        if r<.05 and b<.051:
            continue
        identity = int(b>.068)
        # A small number of red letters on the blue carton are shared with cookies.
        corners = [unpack(cam,p,z) for p in cv2.boxPoints(cv2.minAreaRect(c))]
        if any(pt is None for pt in corners):
            continue
        world = np.array(corners)
        edges = sorted([world[i]-world[0] for i in (1,3)],key=np.linalg.norm)
        width,length = map(np.linalg.norm,edges)
        if not (.028<length<.142 and .016<width<.098):
            continue
        a,d = ((.085,.062),(.064,.045))[identity]
        uv = np.array(cv2.minAreaRect(c)[0])+.5
        pos = unpack(cam,uv,z)
        clipped = x==0 or y==0 or x+w==red.shape[1] or y+h==red.shape[0]
        score = min(.35, b if identity else r) + np.mean(region)*.6 - 12*(abs(a-length)+abs(d-width)) - .36*clipped
        items.append(Box(pos,unit(edges[1]),length,width,identity,score,cam,uv))
    return items


def select(items,index,prior=None):
    def score(item):
        distance = 0 if prior is None else np.linalg.norm(item.top[:2]-prior[:2])
        return item.score-min(1.,12*distance)
    return max((item for item in items if item.identity==index),key=score,default=None)


def top_plane(views,guess):
    """Intersect rays through repeated package centroids to measure support height."""
    estimates = []
    for i in range(2):
        group = [select(items,i) for items in views]
        for j,a in enumerate(group):
            if a is None:
                continue
            for b in group[:j]:
                if b is None:
                    continue
                o,d = pixel_ray(a.cam,*a.uv)
                p,e = pixel_ray(b.cam,*b.uv)
                if d@e>.965:
                    continue
                xyz,err = triangulate_rays([o,p],[d,e])
                if err < .006 and abs(xyz[2]-guess)<.06:
                    estimates.append(xyz[2])
    return float(np.median(estimates)) if estimates else guess


@dataclass
class Oven:
    face: np.ndarray     # center of closed front at support level
    inward: np.ndarray
    width: float
    depth: float
    height: float
    handle: np.ndarray   # top of the vertical pull

    @property
    def right(self):
        return np.cross(self.inward,UP)

    @property
    def hinge(self):
        return self.face - self.right*self.width*.465 + self.inward*.013

    def slot(self,index):
        # Leave space for a fully open jaw next to the control panel.
        lateral = (-.215 if index == 0 else .040) * self.width
        return self.face + self.right*lateral + UP*(self.height*.57)

    def axes(self,theta):
        return (self.right*np.cos(theta)-self.inward*np.sin(theta),
                self.inward*np.cos(theta)+self.right*np.sin(theta))

    def swept(self,theta):
        v = self.handle - self.hinge
        r,n = self.axes(theta)
        return self.hinge + r*(v@self.right) + n*(v@self.inward) + UP*v[2], n


def appliance(cam, plane):
    """Fit the top rectangle, disambiguating its two long sides with the silver pull."""
    _,s,v = cv2.split(cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2HSV))
    height = .213
    z = plane+height
    options = []
    silver = (s<44)&(v>=51)&(v<177)
    pulls = []
    for c in contours(silver):
        x,y,w,h = cv2.boundingRect(c)
        if h<9 or h<1.25*w or cv2.contourArea(c)<28:
            continue
        top = c[:,0,:][c[:,0,1]<y+h*.21]
        if len(top):
            pulls.append([float(np.min(top[:,0]))+w*.245,y+.09*h])
    # The full silhouette keeps the far two edges even if the cover and
    # side colors merge. Their right-angle junction determines the lid plane
    # footprint. Also test the cover alone for partial occlusions.
    for mask in ((s<66)&(v<86), (s<37)&(v>=34)&(v<65)):
        for c in contours(mask):
            if cv2.contourArea(c)<.004*v.size:
                continue
            poly = cv2.approxPolyDP(cv2.convexHull(c),1.45,True)[:,0,:]
            pts = [unpack(cam,uv+.5,z) for uv in poly]
            if any(p is None for p in pts):
                continue
            for i,corner in enumerate(pts):
                edges = [pts[i-1]-corner,pts[(i+1)%len(pts)]-corner]
                short,long = sorted(edges,key=np.linalg.norm)
                a,d = np.linalg.norm(long),np.linalg.norm(short)
                if not (.275<a<.405 and .156<d<.274):
                    continue
                skew = abs(unit(long)@unit(short))
                if skew>.16:
                    continue
                center = corner+.5*(long+short)-height*UP
                for side in (-1,1):
                    r = side*unit(long)
                    n = np.cross(UP,r)
                    # Thin seams can leave the outer edge off the cover mask.
                    depth = max(d,.217)
                    face = center-n*(depth-.5*d)
                    expected = face+r*(.20*a)-n*.034+UP*(height-.021)
                    handle = expected
                    error = .05
                    for uv in pulls:
                        pt = unpack(cam,uv,expected[2])
                        if pt is not None and np.linalg.norm(pt-expected)<error:
                            error = np.linalg.norm(pt-expected)
                            handle = pt
                    score = -10*(abs(a-.344)+abs(d-.218)+error)-1.25*skew
                    score += .35*((face-cam.camera_to_world[:3,3])@n)
                    options.append((score,Oven(face,n,a,depth,height,handle)))
    if options:
        return max(options,key=lambda x:x[0])[1]


def refine_pull(cam, oven):
    """Measure the crosspiece's visible centerline and free end in the wrist view."""
    r,n = oven.right,oven.inward
    x,y = np.meshgrid(np.arange(-.05,.051,.001),np.arange(-.04,.051,.001))
    points = oven.handle+x.reshape(-1,1)*r+y.reshape(-1,1)*n
    rgb,valid = observe(cam,points)
    gray = np.mean(rgb,axis=1)
    mask = (valid & (np.ptp(rgb,axis=1)<22) & (gray>67)&(gray<184)).reshape(x.shape)
    choices = []
    for c in contours(mask,3):
        u,v,w,h = cv2.boundingRect(c)
        if 9<=w<=38 and 18<=h<=65:
            dx = x[v,u]+.0005*w
            dy = y[v,u]+.009
            if abs(dx)<.026 and abs(dy)<.026:
                choices.append((abs(dx)+abs(dy)+abs(w-21)*.001,oven.handle+r*dx+n*dy))
    if choices:
        oven.handle = min(choices,key=lambda a:a[0])[1]
        # Cross-check the face inferred from the distant lid against the
        # observed projection of the handle, allowing for its stand-off.
        anchor = oven.handle-r*(.2*oven.width)+n*.035
        anchor[2] = oven.face[2]
        oven.face = .45*oven.face+.55*anchor


def door_angle(cam,oven):
    """Rank swept door top strips against the visible dark silhouette."""
    best = (-1.,0.)
    top = oven.hinge+UP*oven.height
    for angle in np.arange(0,1.99,.04):
        r,n = oven.axes(angle)
        strip = top+np.linspace(.045,.69*oven.width,40)[:,None]*r
        pts = np.concatenate([strip+d*n for d in (0.,.008,-.008,-.034,.034)])
        rgb,seen = observe(cam,pts)
        dark = ((np.max(rgb,axis=1)<83)&(np.ptp(rgb,axis=1)<22)&seen).reshape(5,-1)
        score = np.mean(dark[:3]) - .46*np.mean(dark[3:])
        if score>best[0]:
            best = score,angle
    return best


def color_near(cam,point,size=.08,index=0):
    uv,depth = project_points(cam,np.array([point]))
    if depth[0]<.01:
        return 0.
    u,v = np.rint(uv[0]).astype(int)
    radius = round(.5*size*cam.intrinsics[0,0]/depth[0])
    patch = cam.rgb[max(0,v-radius):max(0,v+radius),max(0,u-radius):max(0,u+radius)]
    return float(np.mean(ink(patch)[index])) if patch.size else 0.
