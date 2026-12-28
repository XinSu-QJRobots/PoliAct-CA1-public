"""Container observations and support-aware, multi-view pose hypotheses."""
from dataclasses import dataclass
import numpy as np
import cv2
from poliact.perception.rgb_geometry import project_points
from .scene import regions, aim, unit

ORDER = ('sauce','milk','juice')
# approximate dimensions of a small can and cartons, refined with the wrist
LENGTH = {'sauce':.082, 'milk':.143, 'juice':.143}
WIDTH = {'sauce':.064, 'milk':.050, 'juice':.050}


def colors(cam):
    h,s,v = cv2.split(cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2HSV))
    red = ((h < 7)|(h > 168)) & (s > 102) & (v > 45)
    orange = (h >= 8)&(h < 34)&(s > 155)&(v > 47)&((s>184)|(h>18)|(v>126))
    green = (h >= 35)&(h < 88)&(s>70)&(v>23)
    white = (s<57)&(v>78)
    # Brushed metal reflects cool gray, unlike the cabinet and cartons.
    silver = (h>=88)&(h<=137)&(s>12)&(s<140)&(v>24)
    return red, orange, green, white, silver


def near(mask, x,y,r):
    h,w = mask.shape
    a,b = int(round(x)),int(round(y))
    if a+r<0 or b+r<0 or a-r>=w or b-r>=h:
        return 0.
    return float(mask[max(b-r,0):b+r+1,max(a-r,0):a+r+1].mean())


@dataclass
class Mark:
    name: str
    uv: np.ndarray
    hull: np.ndarray
    weight: float
    level: float


class Look:
    def __init__(self, cam, front=False):
        self.cam = cam
        self.front = front
        self.marks = []
        red,orange,green,white,silver = colors(cam)
        self.masks = (red,orange,green,white,silver)
        h,w = red.shape
        # Plate stripes are sparse arcs, whereas milk has a solid field of
        # red print. Suppress green lettering on orange-rich juice labels.
        strong_red = cv2.morphologyEx(red.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        for label,m in enumerate((red, orange, green, silver)):
            for c in regions(m,max(7,h*w*.000053),max(3,int(.009*w))):
                x,y,a,b = cv2.boundingRect(c)
                if max(a,b) > (.32 if front else .73)*max(w,h):
                    continue
                area = cv2.contourArea(c)
                uv = np.asarray(cv2.minAreaRect(c)[0])
                r = max(6,int(.78*max(a,b)))
                g = near(green,*uv,r)
                bright = near(white,*uv,r)
                tomato = near(red,*uv,r)
                q = min(1., np.sqrt(area/(w*h*(.0007 if front else .003))))
                hull = cv2.convexHull(c).reshape(-1,2)
                def add(name,score,level=.56):
                    self.marks.append(Mark(name,uv,hull,q*score,level))
                if label==0:
                    if front or strong_red[y:y+b,x:x+a].mean()>.115:
                        add('milk',(.73 + min(.46,bright*4))/(1+g*7),.77)
                    if g>.015 and near(orange,*uv,r)<.15:
                        add('sauce',.18+min(.5,g*5))
                if label==1:
                    patch = np.s_[y:y+b,x:x+a]
                    # Juice has both orange and yellow print. Penalize isolated
                    # warm red pixels shared with the white-on-red milk label.
                    hue = cv2.cvtColor(cam.rgb[patch],cv2.COLOR_RGB2HSV)[:,:,0]
                    yellow = ((hue>19)&orange[patch]).mean()
                    if yellow>.012 or (orange[patch].mean()>.30 and g<.035 and tomato<.06):
                        add('juice',(.32+min(.98,7*yellow))/(1+5*red[patch].mean()),.77)
                if label==2 and (near(orange,*uv,r)<.13 or tomato>.11):
                    add('sauce',.61+min(.35,tomato*4))
                if label==3 and min(a,b)/max(a,b)>(.33 if front else .48):
                    if near(orange,*uv,max(3,int(.4*min(a,b))))>.12:
                        continue
                    density = area/(a*b)
                    if density>.44 and len(c)>=5:
                        uv = np.array(cv2.fitEllipse(c)[0])
                        add('sauce',2.4*density,1.)
        if not front:
            # Green pasture and blue sky share a long side of the milk carton.
            # Match their positions relative to the nearby red logo. Retain
            # distinct round metal lids, even when touching the milk.
            logos = [m for m in self.marks if m.name=='milk' and m.weight>.36]
            def carton_art(m):
                if m.name!='sauce' or m.level>.9:
                    return False
                for logo in logos:
                    _,_,a,b = cv2.boundingRect(logo.hull)
                    if np.linalg.norm(logo.uv-m.uv)<1.47*max(a,b):
                        return True
                return False
            self.marks = [m for m in self.marks if not carton_art(m)]


@dataclass
class Pose:
    name: str
    xy: np.ndarray
    floor: float
    side: bool
    axis: np.ndarray
    score: float
    support: object

    @property
    def height(self):
        if self.side:
            return WIDTH[self.name]
        if self.name=='sauce' and self.support is None:
            return .094
        return LENGTH[self.name]

    @property
    def radius(self):
        return WIDTH[self.name]/2

    @property
    def grasp(self):
        return self.floor + (self.height*.45 if self.side else self.height-.033)

    def half_size(self, axes):
        extra = .5*(LENGTH[self.name]-WIDTH[self.name]) if self.side else 0.
        return self.radius+extra*abs(self.axis @ axes)


def perimeter(look,mark,z):
    cam = look.cam
    rays = np.column_stack([mark.hull,np.ones(len(mark.hull))]) @ np.linalg.inv(cam.intrinsics).T
    rays = rays @ cam.camera_to_world[:3,:3].T
    o = cam.camera_to_world[:3,3]
    xy = o[:2] + rays[:,:2]*((z-o[2])/np.minimum(rays[:,2:],-.001))
    box = cv2.boxPoints(cv2.minAreaRect(xy.astype('f')))
    edges = np.diff(box,axis=0)[:2]
    size = np.linalg.norm(edges,axis=1)
    return max(size),min(size),unit(edges[np.argmax(size)])


def tabletop(look,table):
    """Recover complete side labels in a rectified wrist view. Use contour
    support as well as color so that a cow logo cannot become a second can.
    """
    cam = look.cam
    red,orange,green,_,metal = look.masks
    h,s,v = cv2.split(cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2HSV))
    # A rolled can has a broad green band across the body. Its long edge
    # gives the closing direction even when the silhouette merges into dark
    # wood. Require both tomato print and red beside the band to exclude the
    # milk pasture and the orange carton logo.
    plane = table+WIDTH['sauce']-.006
    for c in regions(green,max(20,red.size*.00014),4):
        uv = np.asarray(cv2.minAreaRect(c)[0])
        x,y,a,b = cv2.boundingRect(c)
        span = int(.95*max(a,b))
        if near(red,*uv,span)<.022 or not .024<near(orange,*uv,span)<.20:
            continue
        long,short,cross = perimeter(look,Mark('sauce',uv,c[:,0],1.,1.),plane)
        if .049<long<.078 and .016<short<.065:
            p = aim(cam,uv,plane)
            if p is not None:
                score = np.exp(-abs(long-WIDTH['sauce'])/.018)/(1+(short/.06)**2)
                yield 'sauce',p[:2],np.array([-cross[1],cross[0]]),score
    # Touching cartons can share one outer contour. Pair the green end of
    # the milk artwork with its broad red logo on the same rectified face.
    # Pinch slightly toward the exposed end, clear of the neighboring gable.
    plane = table+WIDTH['milk']
    def printed_regions(mask):
        for c in regions(mask,max(18,mask.size*.00008),5):
            uv = np.asarray(cv2.minAreaRect(c)[0])
            p = aim(cam,uv,plane)
            if p is not None:
                yield p[:2],*perimeter(look,Mark('milk',uv,c[:,0],1.,1.),plane)
    fruit = [p for p,a,b,_ in printed_regions(orange) if .076<a<.176 and .030<b<.092]
    logos = [p for p,a,b,_ in printed_regions(red) if .063<a<.117 and .036<b<.073
             and any(np.linalg.norm(p-q)<.105 for q in fruit)]
    for end,long,short,cross in printed_regions(green):
        if not .043<long<.067 or not .011<short<.033:
            continue
        for logo in logos:
            distance = np.linalg.norm(logo-end)
            axis = unit(logo-end)
            if .056<distance<.102 and abs(axis@cross)<.21:
                score = .76*np.exp(-abs(long-WIDTH['milk'])/.02-abs(distance-.078)/.05)
                yield 'milk',end+.047*axis,axis,score
    # Separate the object from both wood finishes near table edges.
    mask = ((s>133)&(v>30))|(v<89)|((h>75)&(s>25))|((s<35)&(v>99))
    mask &= ~((h>10)&(h<24)&(v>160)&(s>62)&(s<175))
    for c in regions(mask,red.size*.0009,3):
        x,y,a,b = cv2.boundingRect(c)
        if max(a,b)>.45*red.shape[1] or y+b>.85*red.shape[0]:
            continue
        roi = np.s_[y:y+b,x:x+a]
        ins = np.zeros((b,a),np.uint8)
        cv2.drawContours(ins,[c],0,1,-1,offset=(-x,-y))
        r,o,g,m = [(col[roi]*ins).sum()/max(1,ins.sum()) for col in [red,orange,green,metal]]
        if r>.13 and r>o*1.6:
            name='milk'
        elif o>.16 and o>r*1.6 and g<.115:
            name='juice'
        elif g>.08 and r+g>.14 and o>.022:
            name='sauce'
        else:
            continue
        plane = table+WIDTH[name]-.004
        rays = np.column_stack([c[:,0],np.ones(len(c))])@np.linalg.inv(cam.intrinsics).T@cam.camera_to_world[:3,:3].T
        origin = cam.camera_to_world[:3,3]
        if np.any(rays[:,2]>-.4):
            continue
        points = origin[:2]+rays[:,:2]*((plane-origin[2])/rays[:,2:])
        rect = cv2.minAreaRect(points.astype('f'))
        width,length = sorted(rect[1])
        if not .034<width<.092 or length<1.48*width or not .085<length<.19:
            continue
        axis = np.diff(cv2.boxPoints(rect),axis=0)[:2]
        xy = np.array(rect[0])
        direction = unit(axis[np.argmax(np.linalg.norm(axis,axis=1))])
        quality = np.exp(-abs(length-LENGTH[name])/.055-abs(width-WIDTH[name])/.051)
        quality /= 1+(np.linalg.norm(xy-origin[:2])/.32)**2
        yield name,xy,direction,quality


def candidates(name,looks,tops,table,avoid=(),hint=None):
    """Compare reprojected label extents and center consensus at both levels.

    A view contributes at most one vote per hypothesis. Shared color patches
    cannot win merely by fragmenting. Keep single-view modes as a fallback.
    """
    result = []
    sides = []
    for look in looks:
        if not look.front:
            if not hasattr(look,'sides'):
                look.sides = list(tabletop(look,table))
            for label,p,axis,q in look.sides:
                if max(t.margin(p) for t in tops)<-.01 and min(np.linalg.norm(t.xy-p) for t in tops)<.52:
                    sides.append((label,p,axis,q))
    for label,p,axis,q in sides:
        if label!=name or any(np.linalg.norm(p-a)<.05 for a in avoid):
            continue
        votes = [s for s in sides if s[0]==name and np.linalg.norm(s[1]-p)<.04]
        score = 2.8*sum(s[-1] for s in votes)+q
        result.append(Pose(name,p,table,True,axis,score,None))
    for top in list(tops)+[None]:
        surface = table if top is None else top.z
        # The visible part of an upright carton may be shorter than its body.
        # Compare both exposed heights by roof size and multiview alignment.
        models = [(False,surface),(True,surface)]
        if top is not None and name!='sauce':
            models.append((False,surface-.065))
        for side,z in models:
            obs = []
            height = WIDTH[name] if side else (.094 if name=='sauce' and top is None else LENGTH[name])
            for k,look in enumerate(looks):
                for mark in look.marks:
                    if mark.name != name:
                        continue
                    if look.front and name=='milk' and mark.weight<.27 and any(m.name=='sauce' and m.level>.9 and np.linalg.norm(m.uv-mark.uv)<1.25*cv2.boundingRect(m.hull)[2] for m in look.marks):
                        continue
                    level = .55 if side else mark.level
                    if not look.front and level < .9:
                        level += .12
                    if name!='sauce' and not side:
                        level = .64 if look.front else .84
                    elev = z+level*height
                    xyz = aim(look.cam, mark.uv, elev)
                    if xyz is None:
                        continue
                    xy = xyz[:2]
                    if top is None and any(np.linalg.norm(xy-p)<.081 and name!=label for label,p,_,_ in sides):
                        continue
                    if top and top.margin(xy)<-.028:
                        continue
                    if top is None and (min(np.linalg.norm(t.xy-xy) for t in tops)>.51 or max(t.margin(xy) for t in tops)>-.012):
                        continue
                    if any(np.linalg.norm(a-xy)<.039 for a in avoid):
                        continue
                    length,width,axis = perimeter(look,mark,elev)
                    if not .008<length<.24 or width>.125:
                        continue
                    quality = mark.weight
                    if not look.front:
                        expected = LENGTH[name] if side else WIDTH[name]
                        quality *= np.exp(-1.7*max(0,abs(np.log(length/expected))-.33))
                        if name!='sauce' and not side:
                            size = .32*length+.68*width
                            quality *= np.exp(-3.8*max(0,abs(np.log(size/WIDTH[name]))-.065))
                            # Account for parallax of the visible sides. Prefer
                            # centered views and compact, nearly square roofs.
                            view_offset = np.linalg.norm(look.cam.camera_to_world[:2,3]-xy)
                            quality /= 1+(view_offset/.17)**2
                        if side and length/width.clip(min=.001)<1.38:
                            quality *= .48
                        if side and mark.level>.9:
                            quality *= .07
                        if side and length < LENGTH[name]*.85:
                            quality *= .62
                    else:
                        quality *= .78
                    if hint is not None:
                        quality *= .53+.8*np.exp(-np.sum((xy-hint)**2)/.004)
                    obs.append((xy,quality,k,axis,look.front,length))
            if not obs:
                continue
            points = np.stack([o[0] for o in obs])
            weights = np.array([o[1] for o in obs])
            ids = np.array([o[2] for o in obs])
            groups = [np.where(ids==i)[0] for i in np.unique(ids)]
            for center in points:
                dist = np.linalg.norm(points-center,axis=1)
                scores = weights*np.exp(-.5*(dist/.022)**2)
                best = [ii[np.argmax(scores[ii])] for ii in groups]
                vote = scores[best]
                if vote.sum()<.035:
                    continue
                xy = np.average(points[best],axis=0,weights=vote**2)
                direction = max(best,key=lambda i:scores[i]*(.25 if obs[i][4] else 1.))
                score = vote.sum()*(1 if top else .9)
                result.append(Pose(name,xy,z,side,obs[direction][3],score,top))
    return sorted(result,key=lambda p:-p.score)


def visible(cam, name, xyz, span=.05, side_print=False):
    uv,depth = project_points(cam,np.array([xyz]))
    if depth[0]<=0:
        return False
    r = max(4,int(cam.intrinsics[0,0]*span/depth[0]))
    red,orange,green,white,silver = colors(cam)
    if name=='milk' and side_print:
        # The wrist may see only the pasture and blue sky on the lower half
        # when the red gable faces away. Require both colors at the grasp.
        if near(green,*uv[0],r)>.035 and near(silver,*uv[0],r)>.095 and near(orange,*uv[0],r)<.03:
            return True
    mask = {'sauce':green|red|silver,'milk':red,'juice':orange}[name]
    return near(mask,*uv[0],r)>.012


def cabinet_order(tops, objects):
    def vote(top):
        s = 0.
        for item in objects:
            if item.support is top:
                s += 2. + min(1.,item.score)
            elif item.support is None:
                s += .4*np.exp(-np.sum((top.xy-item.xy)**2)/.09)
        return s
    return sorted(tops,key=vote,reverse=True)
