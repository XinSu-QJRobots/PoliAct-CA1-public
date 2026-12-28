"""Use calibrated ray geometry for the cabinet, metal pulls, and labeled boxes."""
from dataclasses import dataclass
from itertools import combinations
import cv2
import numpy as np
from poliact.perception.rgb_geometry import pixel_rays, project_points, triangulate_point

Z = np.array([0., 0., 1.])

def unit(v):
    return v / max(np.linalg.norm(v), 1e-8)

def uv(cam, points):
    return project_points(cam, np.atleast_2d(points))[0]

def plane(cam, points, h):
    o,d = pixel_rays(cam, np.atleast_2d(points)+.5)
    return o + d * ((h-o[2]) / d[:,2:3])

def hsv(cam):
    return cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2HSV).transpose(2,0,1)

def blobs(mask, min_area=8):
    _, labels, stats, centers = cv2.connectedComponentsWithStats(np.uint8(mask))
    for i in np.flatnonzero(stats[1:,4] >= min_area)+1:
        x,y,w,h,_ = stats[i]
        yx = np.argwhere(labels[y:y+h,x:x+w]==i)
        yield centers[i], yx[:,::-1] + [x,y]

def axes(points):
    rect = cv2.minAreaRect(np.float32(points))
    box = cv2.boxPoints(rect).astype(float)
    a,b = box[1]-box[0],box[2]-box[1]
    if np.linalg.norm(b)>np.linalg.norm(a): a,b=b,a
    return np.array(rect[0]),unit(a),np.linalg.norm(a),np.linalg.norm(b)

@dataclass
class Cabinet:
    pulls: np.ndarray
    out: np.ndarray
    pitch: float
    table: float
    pixels: np.ndarray
    @property
    def side(self): return np.cross(Z,self.out)
    @property
    def clear(self): return self.pulls[0,2] + .115


def metal(cam):
    _,s,d=hsv(cam)
    for threshold,lo,hi in ((6,51,97),(7,64,96),(5,72,94),(12,45,110)):
        mask=(s<threshold)&(d>=lo)&(d<hi)
        if threshold==12: mask=cv2.morphologyEx(np.uint8(mask),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        for mid,pts in blobs(mask,20*(d.shape[0]/480)**2):
            yield mid,pts


def cabinet(cam,table):
    # The exposed cylindrical grip and its two end brackets form a grey U
    # against the dark wooden face. Score triples by vertical alignment,
    # perspective-corrected spacing, shape similarity and flanking wood.
    _,_,d=hsv(cam)
    dark=cv2.blur(np.float32(d<56),(49,49))
    bars=[]
    for mid,pts in metal(cam):
        xy=plane(cam,pts,table+.16)[:,:2]
        center,axis,L,W=axes(xy)
        x,y=np.int32(mid)
        if .054<L<.17 and .008<W<.075 and dark[y,x]>.12:
            bars.append((mid,pts,L,W,dark[y,x]))
    best,score=None,-np.inf
    for tri in combinations(sorted(bars,key=lambda a:a[0][1])[:30],3):
        centers=np.array([b[0] for b in tri])
        pitch=.072
        h=table+.269
        plane_pts=np.array([plane(cam,pt,h-i*pitch)[0] for i,pt in enumerate(centers)])
        error=np.max(np.linalg.norm(plane_pts[:,:2]-plane_pts[:,:2].mean(0),axis=1))
        if error>.021: continue
        value=sum(b[-1] for b in tri)-error*90-np.std([b[2] for b in tri])*20
        if value<=score: continue
        # Find long axis of the handles from the central span of each U.
        axes3=[]
        for i,(_,pts,*_) in enumerate(tri):
            world=plane(cam,pts,h-i*pitch)
            _,ax,L,W=axes(world[:,:2])
            if ax[0]<0: ax=-ax
            axes3.append(np.r_[ax,0.])
        side=unit(np.mean(axes3,axis=0))
        out=np.cross(side,Z)
        pos=plane_pts.mean(0)
        def wood(sign):
            x,y=np.int32(uv(cam,pos+.067*sign*out)[0])
            return dark[y,x] if 0<=x<d.shape[1] and 0<=y<d.shape[0] else 0.
        if wood(1)>wood(-1): out=-out
        plane_pts[:,:2]=pos[:2]+.005*out[:2]
        best,score=Cabinet(plane_pts,out,pitch,table,centers),value
    return best


def partial_stack(cam,table):
    """Recover a missing pull using two levels and the cabinet silhouette.

    Reproject each hypothesized cabinet onto the dark wood mask. Scoring
    both the inside and outside of its far edge disambiguates which of the
    two neighboring levels is visible when the spacing alone is ambiguous.
    """
    _,_,value=hsv(cam)
    h,w=value.shape
    candidates=[]
    heights=table+.269-np.arange(3)*.072
    for mid,pts in metal(cam):
        if len(pts)<.00018*h*w:continue
        for level,z in enumerate(heights):
            xyz=plane(cam,pts,z)
            _,a,L,W=axes(xyz[:,:2])
            if .065<L<.13 and .012<W<.049:
                candidates.append((level,plane(cam,mid,z)[0],np.r_[a,0.],L))
    best,score=None,-np.inf
    def dark(points):
        coords=uv(cam,points).astype(int)
        x,y=coords.T
        visible=(x>=0)&(x<w)&(y>=0)&(y<h)
        return np.sum(value[y[visible],x[visible]]<62)/len(coords)
    for (i,p,a,l),(j,q,b,m) in combinations(candidates[:100],2):
        err=np.linalg.norm((p-q)[:2])
        if i==j or err>.017 or abs(a@b)<.96:continue
        side=unit(a+np.sign(a@b)*b)
        for out in [np.cross(side,Z),np.cross(Z,side)]:
            pulls=np.tile((p+q)/2,(3,1))+.005*out
            pulls[:,2]=heights
            # Compare the projected roof with points above it and the
            # near front edge with the non-cabinet region in front.
            roof=pulls[0]-.13*side+.027*Z-np.outer(np.linspace(.055,.20,14),out)
            edge=pulls[1]+np.outer(np.linspace(-.10,.10,14),Z)
            s=dark(roof)-dark(roof+.045*Z)+dark(edge-.061*out)-dark(edge+.055*out)
            s-=err*40+(abs(l-.093)+abs(m-.093))*7
            if s>score:
                pixels=uv(cam,pulls-.005*out)-.5
                best,score=Cabinet(pulls,out,.072,table,pixels),s
    return best


def observed_pull(cam,cab,index,guess):
    # Sample the continuous slide locus. Color along the cylindrical rod is
    # stable when the brackets touch other grey regions in projection.
    _,s,d=hsv(cam)
    metal_score=cv2.GaussianBlur(np.float32((s<13)&(d>44)&(d<108)),(3,3),.65)
    travel=np.linspace(-.012,.21,149)
    centers=cab.pulls[index]+np.outer(travel,cab.out)
    def sample(offset):
        pts=centers[:,None]+np.outer(np.linspace(-.032,.032,21),cab.side)+offset*cab.out
        q=uv(cam,pts.reshape(-1,3)).reshape(len(centers),-1,2)
        return cv2.remap(metal_score,np.float32(q-.5),None,cv2.INTER_LINEAR).mean(1)
    strength=sample(0)-.33*(sample(-.014)+sample(.014))
    j=np.argmax(strength-.13*np.abs(travel-guess)/.16)
    if strength[j]>.31:return max(0.,travel[j])
    return None


def rim_extension(cam,cab,index,guess):
    """Fit the wood-to-background silhouette in an overhead wrist view.

    The two strips flank the handle and its brackets. Look for the same
    outward intensity step across the face, independently of metal color.
    From above and behind the lip the visible boundary is its upper edge.
    """
    base=cab.pulls[index]
    origin=cam.camera_to_world[:3,3]
    if origin[2]-base[2]<.10: return None
    side=np.linspace(.060,.095,15)
    span=np.outer(np.r_[-side,side],cab.side)
    travel=np.arange(-.021,.211,.001)
    edge=base+.033*Z+np.outer(travel-.024,cab.out)
    pts=edge[:,None,:]+span
    q,depth=project_points(cam,pts.reshape(-1,3))
    h,w=cam.rgb.shape[:2]
    valid=((depth.ravel()>0)&(q[:,0]>1)&(q[:,0]<w-1)&(q[:,1]>1)&(q[:,1]<h-1))
    valid=valid.reshape(pts.shape[:2])
    pixels=np.float32(q.reshape(*pts.shape[:2],2)-.5)
    gray=cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2GRAY)
    value=cv2.remap(gray,pixels,None,cv2.INTER_LINEAR).astype(float)
    inside,outside=value[:-6],value[6:]
    rise=outside-inside
    votes=valid[:-6]&valid[6:]&(rise>32)&(outside>1.6*inside)
    score=np.mean(votes*np.clip(rise/100,0,1),axis=1)
    d=travel[3:-3]
    # Reject lower panels seen obliquely past the lip. Move further in
    # for another view if a pull fell short of measured hand travel.
    score[d-.024 < (origin-base)@cab.out-.008]=0
    j=np.argmax(score-.10*np.abs(d-guess)/.16)
    if score[j]>.23: return max(0.,float(d[j]))
    return None


def panel_profile(cam,cab,index):
    """Sample the far corner where the closed drawer meets the background."""
    base=cab.pulls[index]
    side=cab.side*np.sign((base-cam.camera_to_world[:3,3])@cab.side)
    span=np.outer(np.linspace(.052,.099,16),side)
    slide=np.outer(np.arange(-.025,.033,.002),cab.out)
    points=base+.028*Z+span[:,None,:]+slide
    q=uv(cam,points.reshape(-1,3)).reshape(*points.shape[:2],2)
    gray=cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2GRAY)
    return cv2.remap(gray,np.float32(q-.5),None,cv2.INTER_LINEAR).astype(float)


def at_stop(rest,opened,current):
    # Only consider rays that actually changed when this drawer opened.
    # Check for the original edge across multiple rows, ignoring the rod.
    changed=rest-opened>42
    good=changed & (np.abs(current-rest)<.38*(rest-opened)+8)
    rows=changed.sum(1)
    return np.sum((rows>=4)&(good.sum(1)>.78*rows))>=7


def refine(front,wrist,cab):
    """Triangulate the center of the top grip. Refine slide normal overhead."""
    _,s,d=hsv(wrist)
    best,score=cab,np.inf
    base=cab.pulls[0]
    for mid,pts in blobs((s<18)&(d>45)&(d<185),50):
        xyz=plane(wrist,pts,base[2])
        c,a,L,W=axes(xyz[:,:2])
        if not .06<L<.14 or W>.05 or np.linalg.norm(c-base[:2])>.07: continue
        normal=np.cross(np.r_[a,0],Z)
        if normal@cab.out<0:normal=-normal
        if normal@cab.out<.82: continue
        # Fit the outward edge and ignore the brackets.
        outer=np.percentile(xyz@normal,98)-.007
        rod=np.r_[c,base[2]]+(outer-c@normal[:2])*normal
        front_uv=cab.pixels[0]+.5+np.diff(uv(front,[base,base+.005*normal]),axis=0)[0]
        point,err,_=triangulate_point([front,wrist],[front_uv,uv(wrist,rod)[0]])
        cost=err+abs(L-.093)*.1+np.linalg.norm(point-base)*.25
        if cost<score and abs(point[2]-base[2])<.028:
            pulls=point-np.outer([0,cab.pitch,2*cab.pitch],Z)
            best,score=Cabinet(pulls,normal,cab.pitch,cab.table,cab.pixels),cost
    return best


def region(cam, center, side, out, width, height, n=100):
    xy=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
    corners=center+np.outer(xy[:,0],side)*width/2+np.outer(xy[:,1],out)*height/2
    M=cv2.getPerspectiveTransform(np.float32(uv(cam,corners)),np.float32((xy+1)*(n-1)/2))
    return cv2.warpPerspective(cam.rgb,M,(n,n))


def vacancy(cam,cab,pull,home):
    """Inspect full width, then favor a reachable clear site near the arm."""
    depth=(pull-cab.pulls[0])@cab.out
    center=pull-(.024+.5*depth)*cab.out
    samples=region(cam,center,cab.side,cab.out,.209,.080)
    h,s,v=cv2.cvtColor(samples,cv2.COLOR_RGB2HSV).transpose(2,0,1)
    occ=cv2.GaussianBlur(np.float32((v>78)|((s>85)&(v>37))),(7,7),2)
    near=cab.side if (home-center)@cab.side>=0 else -cab.side
    if near@cab.side<0:occ=occ[:,::-1]
    occupied=occ.mean(0)>.14
    # If an existing package straddles the middle, make room for a box
    # by sliding it away from the near side with the closed fingers.
    if occupied[27:73].mean()>.30 and occupied[76:].mean()<.3:
        # Center the pusher on the observed package along the slide axis.
        offset=(np.average(np.arange(100),weights=occ.sum(1))-49.5)*.0008
        sweep=center+np.clip(offset,-.022,.022)*cab.out
        return center+.052*near, (sweep+.078*near,sweep-.002*near)
    if occ[:,53:95].mean()<.075:return center+.044*near,None
    if occ[:,27:73].mean()<.075:return center,None
    return center-.059*near,None

@dataclass
class Package:
    center: np.ndarray
    along: np.ndarray
    merit: float
    pixel: np.ndarray


def packages(cam,kind,table,wrist):
    # Locate compact silhouettes on light wood. The cookies wrapper has
    # gold print on white, pudding is dark brown and butter is narrower.
    h,s,v=hsv(cam)
    pudding=kind=='chocolate'
    target=(.09,.056,52) if pudding else (.085,.065,105)
    value=(133 if wrist else 110) if pudding else (148 if wrist else 124)
    mask=cv2.morphologyEx(np.uint8(v<value),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    for mid,p in blobs(mask,48):
        if len(p)>mask.size*.18:continue
        world=plane(cam,p,table+.028)
        c,d,L,b=axes(world[:,:2])
        if not (.047<L<.14 and .027<b<.088): continue
        vals=v[tuple(p[:,::-1].T)]
        sat=s[tuple(p[:,::-1].T)]
        if np.mean(sat)<28:continue
        cost=abs(L-target[0])/.026+abs(b-target[1])/.013+abs(np.median(vals)-target[2])/25
        if np.mean(sat)>170:cost+=1.4
        if not wrist:cost+=.5
        yield Package(np.r_[c,table+.012],np.r_[d,0.],-cost,mid)


def choose(cam,kind,table,near=None,wrist=True):
    options=[]
    for p in packages(cam,kind,table,wrist):
        dist=0 if near is None else np.linalg.norm(p.center-near)
        options.append((p.merit-dist/.034,p))
    if options: return max(options,key=lambda x:x[0])[1]


def support(front,wrist,rough):
    # The center of the box silhouette is near the printed upper face.
    levels=[]
    for kind in ('cookies','chocolate'):
        a=choose(front,kind,rough,wrist=False)
        if a is None:continue
        b=choose(wrist,kind,rough,a.center)
        if b is None or np.linalg.norm(a.center-b.center)>.08: continue
        xyz,err,_=triangulate_point([front,wrist],[a.pixel+.5,b.pixel+.5])
        if err<.012 and abs(xyz[2]-.03-rough)<.05:levels.append(xyz[2]-.03)
    return float(np.median(levels)) if levels else None


def table_height(front,wrist,rough):
    # Wrong initial height moves the front and wrist intersections in
    # different directions. Reassociate at adjacent support planes before
    # discarding a valid match. Each result still comes from two live rays.
    for shift in (0.,-.05,.05):
        height=support(front,wrist,rough+shift)
        if height is not None: return height
    return None


def label(cam,point,kind,along,width=.065):
    crop=region(cam,point,along,np.cross(along,Z),width,.042)
    h,s,d=cv2.cvtColor(crop,cv2.COLOR_RGB2HSV).transpose(2,0,1)
    if kind=='cookies':return np.mean((s>75)&(d>60)&((h<32)|(h>160)))>.055
    # The wood is brown too. Require saturated ink and bright printing.
    ink=(s>100)&(d>22)&(d<165)&((h<26)|(h>160))
    return np.mean(ink)>.045 and np.mean(d>70)>.045
