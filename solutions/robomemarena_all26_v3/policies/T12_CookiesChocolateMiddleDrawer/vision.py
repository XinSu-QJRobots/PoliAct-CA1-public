"""Measurements in metres from calibrated RGB. No inter-episode state."""
from dataclasses import dataclass
import cv2
import numpy as np
from poliact.perception.rgb_geometry import (intersect_horizontal_plane, project_points,
                                             triangulate_point)

Z = np.array([0., 0., 1.])


def unit(v):
    return v / max(np.linalg.norm(v), 1e-7)


def xy(v):
    return np.r_[v[:2], 0.]


def uv(cam, p):
    return project_points(cam, np.asarray(p).reshape(-1, 3))[0][0]


def plane(cam, p, height):
    return intersect_horizontal_plane(cam, *p, height)


def contours(mask):
    return cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]


def gray(cam):
    return cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2GRAY)


def support(a,b,home):
    """Triangulate the dominant textured surface of the flat packages."""
    sift = cv2.SIFT_create(nfeatures=1000,contrastThreshold=.016)
    (ka,da),(kb,db) = [sift.detectAndCompute(gray(c),None) for c in (a,b)]
    prior = home[2]-.24
    if da is None or db is None or len(db)<2:
        return prior
    zs = []
    for m,n in cv2.BFMatcher().knnMatch(da,db,k=2):
        if m.distance>.72*n.distance:
            continue
        pair = [ka[m.queryIdx].pt,kb[m.trainIdx].pt]
        try:
            p,err,_ = triangulate_point([a,b],pair)
        except (ValueError,np.linalg.LinAlgError):
            continue
        if err<.0025 and prior-.10<p[2]<prior+.10:
            zs.append(p[2])
    if len(zs)<4:
        return prior
    zs = np.array(zs)
    votes = np.abs(zs[:,None]-zs)<.005
    peak = np.median(zs[votes[votes.sum(0).argmax()]])
    # The thin biscuit packet and butter carton supply most of the keypoints.
    return float(peak-.013)


@dataclass
class Cabinet:
    shut: np.ndarray
    out: np.ndarray
    pitch: float
    travel: float = 0.
    depth: float = .195
    width: float = .26
    view: object = None

    def covers(self,point,margin=0.):
        """Finite footprint of the cabinet and extended drawer in slide coordinates."""
        delta = point-self.shut
        along = delta@self.out
        return (-self.depth-.026-margin <= along <= self.travel+margin and
                abs(delta@self.across) <= self.width/2+margin)

    @property
    def handle(self):
        return self.shut + self.out*self.travel

    @property
    def across(self):
        return np.cross(Z,self.out)

    def slot(self, side):
        # Centre the opened fingers between the inside front lip and top rail.
        inset = .5*(self.travel+.024)
        return self.handle-self.out*inset+self.across*side*.050


def metal(cam):
    rgb = cam.rgb
    return (np.ptp(rgb,axis=2)<3)&(rgb[:,:,0]>36)&(rgb[:,:,0]<115)


def cabinet(cameras,table):
    """Fit the wood top and stacked rails from any calibrated survey view."""
    options = []
    for cam in cameras:
        r,g,b = cv2.split(cam.rgb.astype('int16'))
        steel = metal(cam)
        for mask in ((r>34)&(r<77)&(r-b>=8)&(r-b<24)&(g>b)&(g<r),
                     (r>31)&(r<95)&(r-b>=6)&(r-b<27)&(g>b)&(g<r)):
            for c in contours(mask):
                if cv2.contourArea(c)<.003*mask.size:
                    continue
                poly = cv2.approxPolyDP(cv2.convexHull(c),.024*cv2.arcLength(c,True),True)[:,0]
                if len(poly)!=4:
                    continue
                pts = [plane(cam,p+.5,table+.27) for p in poly]
                if any(p is None for p in pts):
                    continue
                pts = np.array(pts)
                edges = np.roll(pts,-1,axis=0)-pts
                i = np.argmin(np.linalg.norm(edges,axis=1))
                short = (edges[i]-edges[(i+2)%4])*.5
                long = (edges[(i+1)%4]-edges[(i+3)%4])*.5
                if not .15<np.linalg.norm(short)<.24 or not .21<np.linalg.norm(long)<.32:
                    continue
                # Raised plinth under the bottom drawer, rails centred on each panel.
                center = pts.mean(0)-.099*Z
                normal = unit(np.cross(long,Z))
                slide = unit(unit(short)+normal*np.sign(short@normal))
                for out in (slide,-slide):
                    p = center+out*(np.linalg.norm(short)*.5+.026)
                    pitch = .076
                    bars,depths = project_points(cam,np.array([p+k*pitch*Z for k in (-1,0,1)]))
                    if min(depths)<=.025 or not np.isfinite(bars).all():
                        continue
                    scale = max(2.,np.linalg.norm(bars[0]-bars[2])*.5)
                    strength = 0
                    for u,v in bars:
                        y,x = np.ogrid[:steel.shape[0],:steel.shape[1]]
                        strength += min(1.,np.count_nonzero(steel&((x-u)**2+(y-v)**2<(.54*scale)**2))/(.25*scale**2))
                    width = np.linalg.norm(long)
                    depth = np.linalg.norm(short)
                    err = abs(width-.26)+abs(depth-.195)
                    model = Cabinet(p,out,pitch,depth=depth,width=width,view=cam)
                    options.append((strength-err*22,model))
        if options and max(s for s,_ in options)>2.3:
            break
    return max(options,key=lambda e:e[0])[1] if options else None


def rail_center(cam,xyz,across):
    """Fit a projected horizontal rod locally by masked template overlap."""
    ends,z = project_points(cam,np.array([xyz-.042*across,xyz+.042*across]))
    a,b = ends
    length = np.linalg.norm(b-a)
    if min(z)<.04 or not 6<=length<=max(cam.rgb.shape):
        return None
    expected = uv(cam,xyz)
    radius = int(max(4,length*.22))
    scale = np.linalg.norm(expected-uv(cam,xyz+.012*Z))
    thick = max(2,round(scale*.87))
    vec = np.rint((b-a)*.5).astype(int)
    k = int(max(abs(vec)))+thick+2
    kernel = np.zeros((2*k+1,2*k+1),np.float32)
    cv2.line(kernel,tuple(k-vec),tuple(k+vec),1,thick)
    fit = cv2.filter2D(metal(cam).astype('float32'),-1,kernel/kernel.sum())
    y,x = np.ogrid[:fit.shape[0],:fit.shape[1]]
    dist = np.hypot(x-expected[0],y-expected[1])/radius
    score = fit-.17*dist**2
    j,i = np.unravel_index(np.argmax(score),fit.shape)
    if score[j,i]<.28:
        return None
    return np.array([i+.5,j+.5])


def refine(front,wrist,cab):
    pts = []
    for i in (0,1,-1):
        prior = cab.shut+i*cab.pitch*Z
        pair = [rail_center(c,prior,cab.across) for c in (front,wrist)]
        if any(p is None for p in pair):
            continue
        p,err,_ = triangulate_point([front,wrist],pair)
        if err<.008 and np.linalg.norm(p-prior)<.026:
            pts.append(p-i*cab.pitch*Z)
    if pts:
        cab.shut = np.median(pts,axis=0)
    return bool(pts)


def travel(cam,cab):
    amounts = np.linspace(0.,.205,206)
    steel = metal(cam).astype('float32')
    samples = []
    for d in np.linspace(-.038,.038,13):
        line,depth = project_points(cam,cab.shut+amounts[:,None]*cab.out+d*cab.across)
        line[depth<.045] = -1
        samples.append(cv2.remap(steel,(line-.5).astype('float32')[:,None,:],None,cv2.INTER_LINEAR)[:,0])
    score = np.mean(samples,axis=0)-.9*np.abs(amounts-cab.travel)
    return float(amounts[score.argmax()]) if score.max()>.43 else None


@dataclass
class Box:
    center: np.ndarray
    short: np.ndarray
    height: float
    score: float


def boxes(cam,name,table,cab=None):
    """Classify contrast islands by footprint, print colours and rectangularity."""
    g = gray(cam)
    size = (.060,.081,.014) if name=='cookies' else (.050,.081,.022)
    sw,sl,height = size
    candidates = []
    for threshold in (123,101):
        mask = cv2.morphologyEx((g<threshold).astype('uint8'),cv2.MORPH_CLOSE,np.ones((4,4),'uint8'))
        for c in contours(mask):
            x,y,w,h = cv2.boundingRect(c)
            if min(w,h)<10 or min(x,y)<2 or x+w>=g.shape[1]-1 or y+h>=g.shape[0]-1:
                continue
            corners = [plane(cam,p-.5,table+height*.72) for p in cv2.boxPoints(cv2.minAreaRect(c))]
            if any(p is None for p in corners):
                continue
            p = np.mean(corners,axis=0)
            if cab and cab.covers(p):
                continue
            edges = [corners[i]-corners[0] for i in (1,3)]
            e,f = sorted(edges,key=np.linalg.norm)
            width,length = map(np.linalg.norm,(e,f))
            if not (.023<width<.094 and .047<length<.135):
                continue
            patch = cam.rgb[y:y+h,x:x+w].astype(float)
            roi = np.zeros((h,w),'uint8')
            cv2.drawContours(roi,[c],-1,1,-1,offset=(-x,-y))
            rgb = patch[roi!=0]
            R,G,B = np.mean(rgb,axis=0)
            if R-B<13:
                continue
            bright = (np.mean(rgb,axis=1)>101).mean()
            red = ((rgb[:,0]>1.7*rgb[:,1])&(rgb[:,0]>96)).mean()
            if name=='cookies':
                texture = abs(G-77)/50+abs(R-109)/70+abs(red-.13)*2
            else:
                texture = abs(G-48)/48+abs(R-68)/65+bright+2*red
            shape = abs(np.log(width/sw))*2+abs(np.log(length/sl))*2
            fill = cv2.contourArea(c)/max(1.,np.prod(cv2.minAreaRect(c)[1]))
            score = texture+shape+1.7*(1-fill)
            if score<2.3:
                candidates.append(Box(p,unit(e),height,float(score)))
    return sorted(candidates,key=lambda b:b.score)


def detect(views,name,table,cab,last=None):
    choices = []
    for c in views:
        for box in boxes(c,name,table,cab):
            score = box.score+(0 if last is None else min(.18,np.linalg.norm(last-box.center))*15)
            choices.append((score,box))
    return min(choices,key=lambda e:e[0])[1] if choices else None


def evidence(cam,p,name,radius=.036):
    """Fraction of a projected disc displaying the print of a particular box."""
    coords,depth = project_points(cam,np.array([p,p+radius*cam.camera_to_world[:3,0]]))
    if depth[0]<.04:
        return 0.
    u,v = coords[0]
    r = max(3.,np.linalg.norm(coords[1]-coords[0]))
    y,x = np.ogrid[:cam.rgb.shape[0],:cam.rgb.shape[1]]
    red,green,blue = cv2.split(cam.rgb.astype('int16'))
    if name=='cookies':
        color = (red-blue>35)&(red>69)&(green>23)
    else:
        color = (red-blue>16)&(red>38)&(red<112)&(green<72)
    return float(np.count_nonzero(color&((x-u)**2+(y-v)**2<r*r))/(np.pi*r*r))
