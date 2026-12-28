"""Recover a door coordinate frame and printed carton poses from calibrated RGB."""
from dataclasses import dataclass
import cv2
import numpy as np
from poliact.perception.rgb_geometry import pixel_ray, pixel_rays, project_points, triangulate_rays

UP = np.array([0., 0., 1.])


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def on_plane(cam, uv, z):
    o, d = pixel_rays(cam, np.reshape(uv, (-1, 2)))
    return o + d * ((z - o[2]) / (d[:, 2:3] + 1e-10))


def contours(mask):
    return cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]


def inks(cam):
    r,g,b = cam.rgb.astype(np.int16).transpose(2,0,1)
    blue = (b-r>7)&(b>g)&(b>30)
    red = (r>1.43*g)&(r>1.36*b)&(r>54)
    gold = (g>1.35*b)&(r>1.25*b)&(g>52)
    return blue,red,gold


def print_height(views):
    """Corresponding label texture in multiple wrist views supplies metric scale."""
    sift = cv2.SIFT_create(nfeatures=500, contrastThreshold=.013)
    features = []
    for c in views:
        blue,red,gold = inks(c)
        mask = cv2.dilate((blue|red|gold).astype('uint8'),np.ones((7,7),'uint8'))
        features.append(sift.detectAndCompute(cv2.cvtColor(c.rgb,cv2.COLOR_RGB2GRAY),mask))
    heights = []
    for i, (ka, a) in enumerate(features):
        if a is None:
            continue
        for j, (kb, b) in enumerate(features[:i]):
            if b is None or len(b)<2:
                continue
            for m,n in cv2.BFMatcher().knnMatch(a,b,k=2):
                if m.distance > .75*n.distance:
                    continue
                o,d = pixel_ray(views[i], *ka[m.queryIdx].pt)
                p,e = pixel_ray(views[j], *kb[m.trainIdx].pt)
                if np.linalg.norm(np.cross(d,e))<.1:
                    continue
                q,err = triangulate_rays([o,p],[d,e])
                if err<.003 and .12 < o[2]-q[2] < .7 and q[2]<p[2]:
                    heights.append(q[2])
    if len(heights)<3:
        return None
    z = np.sort(heights)
    counts = np.searchsorted(z,z+.010)-np.arange(len(z))
    i = counts.argmax()
    return float(np.median(z[i:i+counts[i]])) if counts[i]>=3 else None


def sample(cam, image, points):
    points = np.asarray(points)
    uv,depth = project_points(cam,points.reshape(-1,3))
    uv[depth<=0] = -1
    return cv2.remap(image.astype('float32'),uv.astype('float32').reshape(-1,1,2),None,cv2.INTER_LINEAR).reshape(points.shape[:-1])


def neutral(cam):
    return np.ptp(cam.rgb,axis=2)<10


@dataclass
class Oven:
    base: np.ndarray  # bottom center of closed front, including control panel
    axis: np.ndarray  # inward horizontal normal
    width: float
    height: float
    label_z: float
    survey_camera: object = None

    @property
    def right(self):
        return np.cross(self.axis,UP)

    @property
    def pivot(self):
        return self.point(-.49*self.width,.010,.5*self.height)

    def point(self, across, inside, high):
        return self.base + self.right*across + self.axis*inside + UP*high

    def handle(self,cam):
        # Project a family of bars parallel to gravity. The metal crosspieces
        # are brighter than the surrounding matte vertical panel.
        x = np.linspace(.10,.27,45)[:,None,None]*self.width
        z = np.linspace(.16,.84,31)[None,:,None]*self.height
        points = self.point(x,-.032,z)
        gray = cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2GRAY)
        response = sample(cam,np.minimum(gray,130)*neutral(cam),points)
        edge = response[:,[0,1,2,-3,-2,-1]].mean(axis=1)
        evidence = response.mean(axis=1)+edge*.4
        prior = (x.ravel()/self.width-.185)/.035
        i = (evidence-10*prior**2).argmax()
        return self.point(x[i,0,0],-.032,.50*self.height)

    def angle(self,cam):
        """Estimate the swing angle from the leading vertical edge of the leaf."""
        dark = neutral(cam)&(cam.rgb.mean(2)<100)
        angles = np.linspace(0,1.90,96)
        radius = (.79*self.width)*np.array([.6,.81,.94,1.07,1.17])
        delta = (np.cos(angles[:,None])*self.right-np.sin(angles[:,None])*self.axis)
        xy = self.pivot+delta[:,None,:]*radius[None,:,None]
        points = xy[:,:,None,:]+np.linspace(-.40,.40,11)[:,None]*self.height*UP
        density = sample(cam,dark,points).mean(2)
        score = density[:,:3].mean(1)-density[:,3:].mean(1)
        if score.max()<.26:
            return 0.
        return float(angles[score.argmax()])


def roofs(cam, label_z):
    """The long seam between the gray roof and the door determines which way it opens."""
    gray = cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2GRAY)
    metal = neutral(cam)
    for lo in (34,30,26,39,28,32,36,24):
        mask = (gray>=lo)&(gray<75)&metal
        for c in contours(mask):
            if not .005 < cv2.contourArea(c)/gray.size < .78:
                continue
            x,y,w,h = cv2.boundingRect(c)
            if x==0 or y==0 or x+w>=gray.shape[1] or y+h>=gray.shape[0]:
                continue
            corners = cv2.approxPolyDP(c,.018*cv2.arcLength(c,True),True)
            if len(corners)!=4 or not cv2.isContourConvex(corners):
                continue
            # Infer camera-to-roof distance from the aspect and angular extent
            # of the roof. Printed packages provide a second estimate of scale.
            def rect(z):
                xy = on_plane(cam,c.reshape(-1,2)+.5,z)[:,:2].astype('f')
                return cv2.minAreaRect(xy)
            eye = cam.camera_to_world[2,3]
            _,size,_ = rect(eye-1.)
            long,short = max(size),min(size)
            if not 1.42 < long/max(short,1e-5) < 2.1:
                continue
            roof_z = eye-.344/long
            consistent = label_z is None or abs(label_z+.199-roof_z)<.075
            if label_z is not None and consistent:
                roof_z = label_z+.199
            center,size,angle = rect(roof_z)
            width,depth = max(size),min(size)
            vertices = cv2.boxPoints((center,size,angle))
            sides = np.diff(vertices,axis=0)
            axis = unit(np.r_[sides[np.linalg.norm(sides,axis=1).argmin()],0.])
            top = np.r_[center,roof_z]
            up_edge = np.cross(axis,UP)*np.linspace(-.44,.44,36)[:,None]*width
            extension = (depth*.5+np.linspace(.005,.017,6))[:,None]*axis
            a,b = [sample(cam,metal&(gray<85),top+up_edge[:,None,:]+sgn*extension).mean() for sgn in (1,-1)]
            if a>b:
                axis = -axis
            score = max(a,b)-min(a,b)-abs(np.log((width/depth)/1.73))
            h = width*.525
            # A blurred seam can merge the thin door cap into the main roof.
            # Its depth then already includes the strip in front of the seam.
            cap = float(np.clip(.645*width-depth,0.,.021)) if depth>.60*width else .021
            base = top-axis*(depth*.5+cap)-UP*h
            labels = label_z if label_z is not None and consistent else roof_z-.199
            if score>.17:
                yield score*(1. if consistent else .3),Oven(base,axis,width,h,labels,cam)


@dataclass
class Box:
    center: np.ndarray
    long: np.ndarray
    height: float
    width: float
    span: float
    score: float


def packages(cam,name,oven,near=None):
    blue,red,gold = inks(cam)
    labels = blue|red|gold
    z = oven.label_z
    scale = cam.intrinsics[0,0]/max(.1,cam.camera_to_world[2,3]-z)
    k = max(3,min(31,int(.012*scale))|1)
    grouped = cv2.morphologyEx(labels.astype('uint8'),cv2.MORPH_CLOSE,np.ones((k,k),'uint8'))
    for c in contours(grouped):
        area = cv2.contourArea(c)
        if area<.00007*labels.size:
            continue
        xy = on_plane(cam,c.reshape(-1,2)+.5,z)[:,:2].astype('f')
        rect = cv2.minAreaRect(xy)
        small,big = sorted(rect[1])
        if not .011 < small < .078 or not .024 < big < .122:
            continue
        x,y,w,h = cv2.boundingRect(c)
        inside = cv2.drawContours(np.zeros((h,w),'uint8'),[c],0,1,-1,offset=(-x,-y)).astype(bool)
        cool,warm,yellow = [m[y:y+h,x:x+w][inside].mean() for m in (blue,red,gold)]
        if name=='cream':
            if cool<.50 or warm>.033:
                continue
            quality = cool
            nominal = .080
        else:
            if cool<.04 or (warm<.015 and yellow<.15):
                continue
            quality = min(1.,warm*7+yellow)
            nominal = .064
        corners = cv2.boxPoints(rect)
        sides = np.diff(corners,axis=0)
        long = unit(np.r_[sides[np.linalg.norm(sides,axis=1).argmax()],0.])
        center = np.r_[rect[0],z-.009]
        delta = center-oven.base
        if delta@oven.axis > -.005 and abs(delta@oven.right) < .65*oven.width:
            continue
        penalty = abs(np.log(big/nominal)) + abs(np.log(small/.042))
        if near is not None:
            penalty += np.linalg.norm(center-near)/.04
        if x*y==0 or x+w>=labels.shape[1] or y+h>=labels.shape[0]:
            penalty += 1.
        yield Box(center,long,.018,small,big,(.6+quality)*np.exp(-penalty))


def best_box(views,name,oven,near=None):
    options = [b for cam in views for b in packages(cam,name,oven,near)]
    return max(options,key=lambda b:b.score,default=None)


def standing_box(cam,name,oven):
    """An end-standing carton presents a narrow blue spine in the front view.

    Use the lower end of the spine, since its centroid is well above the
    support plane. The short edge points along the insertion direction after
    a slip during horizontal carry.
    """
    r,g,b = cam.rgb.astype(np.int16).transpose(2,0,1)
    blue = (b>r+2)&(b>=g)&(b>19)
    height = .081 if name=='cream' else .064
    table = oven.label_z-.018
    options = []
    for c in contours(blue):
        x,y,w,h = cv2.boundingRect(c)
        if h < 1.65*w or cv2.contourArea(c)<.00009*blue.size:
            continue
        bottom = on_plane(cam,[[x+.5*w,y+h]],table)[0]
        center = bottom-.021*oven.right+UP*(height-.020)
        d = center-oven.base
        if not -.8*oven.width < d@oven.axis < -.042 or abs(d@oven.right)>.59*oven.width:
            continue
        uv,depth = project_points(cam,[bottom,bottom+UP*height])
        if min(depth)<=0:
            continue
        error = abs(h-np.linalg.norm(uv[0]-uv[1]))/h
        if error<.42:
            options.append(Box(center,oven.right,height,.019,.042,1.-error))
    return max(options,key=lambda b:b.score,default=None)


def visible_at(obs,name,point,radius):
    for cam in obs.cameras.values():
        uv,depth = project_points(cam,[point])
        if depth[0]<.03 or not np.isfinite(uv).all():
            continue
        u,v = np.rint(uv[0]).astype(int)
        r = int(cam.intrinsics[0,0]*radius/depth[0])
        blue,red,gold = inks(cam)
        mask = blue if name=='cream' else red|gold
        h,w = mask.shape
        if 0<=u<w and 0<=v<h and mask[max(0,v-r):v+r+1,max(0,u-r):u+r+1].sum()>max(6,.022*r*r):
            return True
    return False
