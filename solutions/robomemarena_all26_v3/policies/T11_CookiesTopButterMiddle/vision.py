"""Thin carton recognition and occupancy in open drawers."""
from dataclasses import dataclass
import numpy as np
import cv2
from .geometry import UP, plane, pixels, rectify, hsv, project_points


def optical_center(cam,z):
    return plane(cam,cam.intrinsics[:2,2],z)


@dataclass
class Package:
    xyz: np.ndarray
    long: np.ndarray
    length: float
    width: float
    quality: float


def ink(rgb):
    h,s,v = hsv(rgb)
    red = ((h<11)|(h>170))&(s>130)&(v>61)
    gold = (h>=11)&(h<30)&(s>90)&(v>65)
    blue = (h>90)&(h<145)&(s>62)&(v>45)
    return red,gold,blue


def signature(rgb,name):
    """Score visible parts of a label, allowing a heading or picture to be hidden."""
    r,g,b = [m.mean() for m in ink(rgb)]
    if name=='cookies':
        heading,photo = min(1.,r/.09),min(1.,g/.22)
        return max(heading*photo,.48*photo,.24*heading)*np.exp(-7*b)
    heading,print_ink,sky = min(1.,r/.15),min(1.,g/.18),min(1.,b/.045)
    full = heading*print_ink*(.25+.75*sky)
    # Blue artwork paired with either warm color is strong evidence even
    # on its own. Metric size, aspect and agreement across views break ties.
    return max(full,.72*sky*max(heading,print_ink),.12*sky)


def packages(cam,name,z,cab=None,near=None):
    center = optical_center(cam,z) if near is None else np.r_[near[:2],z]
    if center is None:
        return []
    size = 1.03 if near is None else .24
    p = rectify(cam,center,(size,size),scale=800 if near is None else 1200)
    _,s,v = hsv(p.rgb)
    proposals = []
    for mask in [((v<145)|(s>87))&(v>1), (s>79)&(v>40)]:
        mask = cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
        for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(c)<.00045*p.scale**2:
                continue
            uv,(l,b),a = cv2.minAreaRect(c)
            if l<b:
                l,b,a = b,l,a+90
            l,b = l/p.scale,b/p.scale
            if not (.04<l<.128 and .016<b<.092):
                continue
            area = cv2.contourArea(c)/(p.scale**2*l*b)
            if area<.43:
                continue
            xyz = p.world(uv)
            if cab is not None:
                r = xyz-cab.top
                if -.31<r@cab.out<.018 and abs(r@cab.side)<cab.width*.54:
                    continue
            distance = np.linalg.norm(xyz-center)
            if near is not None and distance>.057:
                continue
            x,y,w,h = cv2.boundingRect(c)
            shape = np.zeros((h,w),np.uint8)
            cv2.drawContours(shape,[c-[x,y]],-1,1,-1)
            sample = p.rgb[y:y+h,x:x+w][shape>0]
            prob = signature(sample.reshape(-1,1,3),name)
            if prob<.02:
                continue
            length,width = (.082,.060) if name=='cookies' else (.077,.038)
            mismatch = abs(np.log(l/length))+abs(np.log(b/width))
            quality = prob*area*np.exp(-2.2*mismatch-distance*(8 if near is not None else .72))
            angle = np.deg2rad(a)
            d = np.array([np.cos(angle),np.sin(angle),0])
            proposals.append(Package(xyz,d,l,b,quality))
    return sorted(proposals,key=lambda r:-r.quality)


def best_package(views,name,z,cab=None,near=None):
    proposals = [p for cam in views for p in packages(cam,name,z,cab,near)]
    if not proposals:
        return None
    def merit(p):
        agree = [q.quality for q in proposals if np.linalg.norm(q.xyz-p.xyz)<.026]
        return p.quality+.06*sum(sorted(agree,reverse=True)[1:5])
    return max(proposals,key=merit)


def hand_evidence(cam,xyz,name,gap):
    """Combine the visible face with the short dimension measured by the jaws."""
    point = pixels(cam,xyz)[0]
    if not np.isfinite(point).all():
        return False
    x,y = np.rint(point).astype(int)
    _,depth = project_points(cam,xyz[None,:])
    radius = int(np.clip(.042*cam.intrinsics[0,0]/max(depth[0],.05),7,155))
    crop = cam.rgb[max(0,y-radius):max(0,y+radius),max(0,x-radius):max(0,x+radius)]
    if crop.size<100:
        return False
    r,g,b = [m.mean() for m in ink(crop)]
    # Fingers can cover the blue panel on butter. Its shorter grip span
    # distinguishes it from cookies even with only warm printing visible.
    if name=='cookies':
        return .049<gap<.078 and r+g>.032 and b<.25*(r+g)
    return .018<gap<=.049 and r+g+b>.032 and (g>.012 or b>.008 or r>.055)


def drawer_patch(cam,cab,row,pull):
    handle = cab.handle(row,pull)
    # The upper handle overhangs the rear of the middle drawer. Reserve
    # extra space for that bar and for the opening gripper fingers.
    depth = max(.055,pull-(.080 if row else .025))
    mid = handle-(.042+depth/2)*cab.out
    return rectify(cam,mid,(cab.width-.027,depth),cab.side,-cab.out,scale=900.)


def free_space(cam,cab,row,pull,length,width):
    """Prefer a clear footprint with margin to the lip, rails and cabinet overhang."""
    patch = drawer_patch(cam,cab,row,pull)
    h,s,v = hsv(patch.rgb)
    # Leave space on both sides for release errors. Bridging an occupied area
    # and a rail leaves a carton tipped up and blocks closure.
    occupied = ((s>85)&(v>35)) | (v>74)
    cost = cv2.dilate(occupied.astype(np.uint8),np.ones((17,17),np.uint8))
    options = []
    wh = np.array(cost.shape[::-1])/patch.scale
    for along,across,d in ((length,width,cab.side),(width,length,cab.out)):
        dx,dy = (wh-[along,across])/2-.015
        for x in np.linspace(-max(0,dx),max(0,dx),15):
            for y in np.linspace(-max(0,dy),max(0,dy),9):
                uv = (wh/2+[x,y])*patch.scale
                i,j = np.round(uv-.5*np.array([along,across])*patch.scale).astype(int)
                area = cost[max(0,j):j+round(across*patch.scale),max(0,i):i+round(along*patch.scale)]
                risk = area.mean() if area.size else 1.
                penalty = 32*(max(-dx,0)+max(-dy,0))+abs(x)+2.*abs(y)
                options.append((risk*4+penalty,patch.world(uv),d,risk))
    _,target,d,risk = min(options,key=lambda p:p[0])
    if risk>.005 or abs((target-cab.top)@cab.side)>.037:
        # A flat low package can support the thin carton entirely below the
        # rim. Center over it when there is no floor footprint with clearance.
        n,labels,stats,centers = cv2.connectedComponentsWithStats(occupied.astype(np.uint8))
        for i in sorted(range(1,n),key=lambda i:-stats[i,4]):
            w,b = stats[i,2:4]/patch.scale
            if .052<w<.108 and .024<b<.07 and stats[i,4]>.53*stats[i,2]*stats[i,3]:
                inset = np.array([length,width])/2+.019
                uv = np.clip(centers[i]/patch.scale,inset,wh-inset)*patch.scale
                return patch.world(uv),cab.side
    return target,d


def seating(before,after,cab,row,pull,target,name):
    a,b = [drawer_patch(cam,cab,row,pull) for cam in (before,after)]
    change = np.max(abs(a.rgb.astype(float)-b.rgb),axis=2)>25
    red,gold,blue = ink(b.rgb)
    h,w = change.shape
    x,y = np.mgrid[:h,:w]
    pos = target-b.origin
    local = (x-pos@b.dy*b.scale)**2+(y-pos@b.dx*b.scale)**2<(.064*b.scale)**2
    # Test the newly visible print so an existing drawer occupant cannot
    # supply the evidence. Butter has a blue panel and a narrower footprint.
    printed = local&change&(red|gold|blue)
    if printed.sum()<=70:
        return False
    blue_fraction = blue[printed].mean()
    warm = (red|gold)[printed].sum()
    if name=='cookies':
        return warm>70 and blue_fraction<.075
    span = np.ptp(np.quantile(np.argwhere(printed),[.02,.98],axis=0),axis=0)/b.scale
    return warm>40 and (blue_fraction>.045 or (min(span)<.044 and red[printed].mean()>.28))
