"""Calibrated geometry and a hinged appliance model. Distances are in metres."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares
from poliact.perception.rgb_geometry import pixel_rays, project_points

UP = np.array([0., 0., 1.])


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def flat(v):
    return v - UP * v[2]


def plane(cam, uv, height):
    o, d = pixel_rays(cam, np.asarray(uv).reshape(-1, 2))
    return o + d * ((height - o[2]) / d[:, 2:])


def project(cam, xyz):
    uv, _ = project_points(cam, np.array(xyz).reshape(-1, 3))
    return uv


def matches(a, b, fa, fb):
    """Intersect mutual texture correspondences with parallax and epipolar checks."""
    if fa[1] is None or fb[1] is None or min(len(fa[0]),len(fb[0])) < 4:
        return np.empty((0,3))
    matcher = cv2.BFMatcher()
    pairs = matcher.knnMatch(fa[1],fb[1],k=2)
    back = matcher.match(fb[1],fa[1])
    good = [(p.queryIdx,p.trainIdx) for p,q in pairs if p.distance < .79*q.distance and back[p.trainIdx].trainIdx == p.queryIdx]
    if not good:
        return np.empty((0,3))
    o, d = pixel_rays(a,np.array([fa[0][i].pt for i,j in good]))
    w, e = pixel_rays(b,np.array([fb[0][j].pt for i,j in good]))
    cos = (d*e).sum(1)
    t = ((d-cos[:,None]*e) @ (w-o))/np.maximum(1-cos**2,1e-7)
    u = t*cos-e@(w-o)
    x,y = o+d*t[:,None],w+e*u[:,None]
    ok = (cos<.993)&(t>.07)&(u>.07)&(np.linalg.norm(x-y,axis=1)<.004)
    return ((x+y)*.5)[ok]


def survey_points(cams):
    sift=cv2.SIFT_create(nfeatures=850,contrastThreshold=.018)
    features=[sift.detectAndCompute(cv2.cvtColor(c.rgb,cv2.COLOR_RGB2GRAY),None) for c in cams]
    parts=[]
    for i,cam in enumerate(cams):
        for j in range(i):
            if np.linalg.norm(cam.camera_to_world[:3,3]-cams[j].camera_to_world[:3,3])>.065:
                parts.append(matches(cam,cams[j],features[i],features[j]))
    return np.vstack(parts) if parts else np.empty((0,3))


@dataclass
class Oven:
    base: np.ndarray       # centre of the front lower edge
    inward: np.ndarray
    right: np.ndarray
    width: float
    height: float
    handle: np.ndarray    # upper end of the vertical pull
    confidence: float

    @property
    def hinge(self):
        return self.base-self.right*(self.width*.48)+self.inward*.012+UP*(self.handle[2]-self.base[2])

    def arc(self,angle):
        arm=self.handle-self.hinge
        return self.hinge+np.cos(angle)*arm-np.sin(angle)*np.cross(UP,arm)

    def local(self,x):
        return (x-self.base)@np.array([self.right,self.inward,UP]).T

    def door_angle(self,cam,closed):
        """Match the silhouette of the moving panel against the newly dark pixels."""
        dark=(cam.rgb.max(2)<85)&(np.ptp(cam.rgb,axis=2)<19)
        observed=dark & (closed.rgb.max(2)>96)
        # An uninformative view is distinct from a measured closed panel.
        score,angle=0.,None
        background=closed.rgb.max(2)>96
        for t in np.linspace(.06,1.98,97):
            u=self.right*np.cos(t)-self.inward*np.sin(t)
            n=np.cross(UP,u)
            mask=np.zeros(dark.shape,'uint8')
            # Only the frame is opaque. The control panel stays on the casing.
            for inset,fill in ((0.,1),(.041,0)):
                points=[self.hinge+u*s+UP*h for s in (.004+inset,self.width*.79-inset) for h in (-self.height+.022+inset,.019-inset)]
                poly=cv2.convexHull(np.rint(project(cam,points)).astype(np.int32))
                cv2.fillConvexPoly(mask,poly,fill)
            active=(mask!=0)&background
            val=np.sum(active&observed)-.49*np.sum(active)
            if val>score:
                score,angle=val,t
        return float(angle) if score>.00009*dark.size else None

    def overhead_angle(self,cam):
        """Inspect the top rail from above, independent of front-view contrast.

        Look for a dark radial strip with a bright tabletop on the far side.
        A foreshortened vertical panel can obscure the near side of the rail.
        """
        H,W=cam.rgb.shape[:2]
        eye=cam.camera_to_world[:3,3]
        if eye[2]<self.handle[2]+.095:
            return None
        def sample(xyz):
            uv=project(cam,xyz)
            ok=np.isfinite(uv).all(1)&(uv[:,0]>1)&(uv[:,0]<W-1)&(uv[:,1]>1)&(uv[:,1]<H*.74)
            idx=np.nan_to_num(uv[ok]).astype(int)
            vals=np.full(len(uv),np.nan)
            vals[ok]=cam.rgb[idx[:,1],idx[:,0]].max(1)
            return vals
        angles=np.linspace(0,1.95,131)
        direction=np.cos(angles[:,None])*self.right-np.sin(angles[:,None])*self.inward
        normal=np.cross(UP,direction)
        rail=self.hinge+.019*UP+direction[:,None,:]*np.linspace(.082,self.width*.735,24)[None,:,None]
        delta=normal[:,None,:]*np.array([-.031,-.008,0,.008,.031])[None,:,None]
        values=sample(rail[:,:,None,:]+delta[:,None,:,:]).reshape(len(angles),-1,5)
        dark=(values[:,:,1:4]<80).mean(2)
        flank=(values[:,:,[0,4]]>105).any(2)
        scores=(dark*flank).mean(1)
        i=np.argmax(scores)
        if scores[i]>.32:
            return float(angles[i])
        return None


def fit_shell(cam,poly,z):
    # The casing has one broad door face and two short side faces. Fit its
    # projected convex hull, independent of where it sits or which way it faces.
    w,d,h=.34,.22,.18
    cloud=np.array([[s,l,v] for s in (-w/2,w/2) for l in (0,d) for v in (0,h)])
    directions=np.column_stack([np.cos(np.arange(0,2*np.pi,.16)),np.sin(np.arange(0,2*np.pi,.16))])
    target=(poly@directions.T).max(0)
    mid=plane(cam,[(poly.min(0)+poly.max(0))/2],z+h/2)[0]
    def pose(params):
        x,y,yaw=params
        right=np.array([np.cos(yaw),np.sin(yaw),0.])
        inward=np.cross(UP,right)
        return np.array([x,y,z])-inward*d/2,right,inward
    def error(params):
        base,r,n=pose(params)
        uv=project(cam,base+cloud@np.stack([r,n,UP]))
        return (uv@directions.T).max(0)-target
    best=None
    for yaw in (0,np.pi/2,np.pi/4,-np.pi/4):
        sol=least_squares(error,[*mid[:2],yaw],loss='soft_l1',f_scale=1.1,max_nfev=22)
        base,r,n=pose(sol.x)
        if (cam.camera_to_world[:3,3]-base)@n>0:
            base,r,n=base+n*d,-r,-n
        if best is None or sol.cost<best[0]:
            best=(sol.cost,base,r,n)
    cost,base,r,n=best
    if cost>630:
        return None
    # The bright metal connector joins a darker vertical rod to the door.
    top=base+UP*(h-.02)+r*w*.20-n*.034
    uv=project(cam,[top,top+n*.034])
    H,W=cam.rgb.shape[:2]
    crop=np.zeros((H,W),'uint8')
    cv2.line(crop,tuple(np.rint(uv[0]).astype(int)),tuple(np.rint(uv[1]).astype(int)),1,max(4,int(W*.018)))
    gray=cam.rgb.max(2)
    y,x=np.nonzero((crop>0)&(gray>92)&(np.ptp(cam.rgb,axis=2)<10))
    if len(x)>3:
        cap=plane(cam,np.column_stack([x+.5,y+.5]),top[2]+.006)
        delta=np.median((cap-top)@r)
        top=top+r*np.clip(delta,-.008,.008)*.55
    return Oven(base,n,r,w,h,top,1-cost/300+min(1.,len(x)/(W/25)))


def find_oven(cam,table):
    gray=cam.rgb.max(2)
    mask=(gray<71)&(np.ptp(cam.rgb,axis=2)<12)
    H,W=mask.shape
    found=[]
    for c in cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(c)
        if x*y==0 or y+h>=H or not .013*W*H<cv2.contourArea(c)<.21*W*H or not .53<w/h<2.1:
            continue
        hull=cv2.convexHull(c)[:,0,:]+.5
        # Feet raise the shell above the tabletop.
        candidate=fit_shell(cam,hull,table+.03)
        if candidate is not None:
            found.append(candidate)
    return max(found,key=lambda c:c.confidence,default=None)
