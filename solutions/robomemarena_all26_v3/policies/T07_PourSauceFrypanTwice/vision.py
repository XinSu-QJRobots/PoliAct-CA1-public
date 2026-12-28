"""Localize the can lid, pan aperture and twin rack openings using calibrated RGB."""
import cv2
import numpy as np
from poliact.perception.rgb_geometry import (
    project_points, pixel_rays, intersect_horizontal_plane, triangulate_views_robust,
)

# Physical sizes measured by front/wrist parallax. The lid is a more stable
# landmark than the foreshortened label, especially for a top-down view.
LID_HEIGHT = .073
GRASP_HEIGHT = .035
RIM_HEIGHT = .14


def on_plane(cam, uv, z):
    return intersect_horizontal_plane(cam, float(uv[0]), float(uv[1]), float(z))


def pixels(cam, points):
    return np.asarray(project_points(cam, np.asarray(points).reshape(-1, 3))[0])


def contours(mask):
    return cv2.findContours(mask.astype('uint8'), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]


def cap_mask(cam):
    rgb = cv2.GaussianBlur(cam.rgb, (3, 3), .72)
    r, g, b = cv2.split(rgb.astype(np.int16))
    # The steel lid is cool against both the warm wood and the neutral rack.
    return (b-r >= np.maximum(5, .055*b)) & (b-g >= 2) & (b > 22)


def label_mask(cam):
    r, g, b = cv2.split(cam.rgb.astype(np.int16))
    return ((r > 32) & (r > 2.1*g) & (r > 2.6*b)) | ((g > 26) & (g > 1.7*r) & (g > 1.55*b))


def cap(cam, expected=None):
    mask = cap_mask(cam).astype('uint8')
    kernel = np.ones((3, 3), 'uint8')
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    best, uv = 0., None
    for contour in contours(mask):
        area = cv2.contourArea(contour)
        if area < .00009*mask.size or area > .23*mask.size or len(contour) < 5:
            continue
        c, sizes, _ = cv2.fitEllipse(contour)
        if min(sizes) < .30*max(sizes) or min(sizes) < 3:
            continue
        # Dampen the effect of the tab protruding beyond the circular lid.
        u = np.array(c)+.5
        x, y, w, h = cv2.boundingRect(contour)
        segment = np.zeros((h, w), 'uint8')
        cv2.fillConvexPoly(segment, cv2.convexHull(contour)-[x, y], 1)
        dist = cv2.distanceTransform(np.pad(segment, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        yi, xi = np.where(dist >= .91*dist.max())
        inner = np.array([x+xi.mean(), y+yi.mean()])+.5
        u = .4*u + .6*inner
        score = area * min(sizes)/max(sizes)
        if expected is not None:
            score /= 1+(np.linalg.norm(u-expected)/(.1*mask.shape[0]))**2
        if score > best:
            best, uv = score, u
    return uv


def basin(cam):
    """Find the light, round floor surrounded by the dark pan wall, ignoring its handle."""
    gray = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    best, center = 0., None
    for level in (92, 68, 115):
        for c in contours(gray > level):
            area = cv2.contourArea(c)
            if not .0007*h*w < area < .25*h*w or len(c) < 6:
                continue
            x, y, dx, dy = cv2.boundingRect(c)
            if x == 0 or y == 0 or x+dx >= w or y+dy >= h:
                continue
            (u, v), (a, b), ang = cv2.fitEllipse(c)
            if min(a,b) < .41*max(a,b):
                continue
            similarity = min(1., 4*area/(np.pi*a*b))
            if similarity < .8:
                continue
            t = np.arange(64)*np.pi/32
            r = np.deg2rad(ang)
            rot = np.array([[np.cos(r),np.sin(r)], [-np.sin(r),np.cos(r)]])
            q = np.c_[a*np.cos(t), b*np.sin(t)] @ rot
            def samples(scale):
                xy = np.rint([u,v]+scale*q).astype(int)
                return gray[xy[:,1].clip(0,h-1),xy[:,0].clip(0,w-1)].astype(float)
            contrast = np.mean(samples(.38)-samples(.525) > 34)
            score = contrast * similarity * np.sqrt(area)
            if contrast > .53 and score > best:
                best, center = score, np.array([u+.5, v+.5])
    return center


def fused(views, detector, z, anchor):
    cams, uvs, single = [], [], []
    for cam in views:
        uv = detector(cam)
        if uv is None:
            continue
        pt = on_plane(cam, uv, z)
        if pt is None or np.linalg.norm(pt[:2]-anchor) > .68:
            continue
        single.append(pt)
        cams.append(cam)
        uvs.append(uv)
    if not single:
        return None, False
    if len(cams) > 1:
        try:
            xyz, _, _, ids = triangulate_views_robust(cams, uvs, max_reproj_px=5.)
            if len(ids) >= 2 and abs(xyz[2]-z) < .14 and np.linalg.norm(xyz[:2]-anchor) < .65:
                return xyz, True
        except (ValueError, RuntimeError):
            pass
    return np.median(single, axis=0), False


def locate(views, table, anchor):
    lid, stereo = fused(views, cap, table+LID_HEIGHT, anchor)
    if lid is None:
        return None
    z = table
    if stereo and abs(lid[2]-table-LID_HEIGHT) < .065:
        z = lid[2]-LID_HEIGHT
    return np.r_[lid[:2], z+GRASP_HEIGHT]


def refine(cam, estimate):
    top = estimate + [0., 0., LID_HEIGHT-GRASP_HEIGHT]
    uv = cap(cam, pixels(cam, top)[0])
    if uv is not None:
        hit = on_plane(cam, uv, top[2])
        if hit is not None and np.linalg.norm(hit-top) < .057:
            return np.r_[.18*top[:2]+.82*hit[:2], estimate[2]]
    return estimate


def near_label(cam, xyz, radius=.057):
    uv, depth = project_points(cam, np.asarray(xyz).reshape(1, 3))
    if depth[0] <= 0:
        return False
    r = int(max(4, radius*cam.intrinsics[0, 0]/depth[0]))
    x, y = np.rint(uv[0]).astype(int)
    h, w = cam.rgb.shape[:2]
    if x+r < 0 or y+r < 0 or x-r >= w or y-r >= h:
        return False
    roi = (cap_mask(cam) | label_mask(cam))[max(0,y-r):y+r+1, max(0,x-r):x+r+1]
    return int(roi.sum()) >= max(4, .003*r*r)


def _rim_points(cam, uv, height):
    origin, rays = pixel_rays(cam, uv)
    origin = np.asarray(origin).reshape(-1, 3)[0]
    rays = rays[rays[:, 2] < -.12]
    if len(rays) < 3 or origin[2] <= height:
        return None
    points = origin + rays * ((height-origin[2])/rays[:, 2:3])
    return np.ascontiguousarray(points[:, :2], dtype='float32')


def _rack_view(cam, table, overhead):
    """Fit a pair of wells or a single visible aperture to the rim plane."""
    rgb = cv2.GaussianBlur(cam.rgb, (3, 3), .75)
    r, g, b = cv2.split(rgb.astype(np.int16))
    neutral = (np.abs(r-b) < np.maximum(10, .07*r)) & (np.abs(g-b) < 10) & (r > 12)
    mask = cv2.morphologyEx(neutral.astype('uint8'), cv2.MORPH_OPEN, np.ones((5,5),'uint8'))
    shapes = list(contours(mask))
    if overhead:
        # From above, a rim can enclose two separate dark cavities, even
        # when a cropped outer contour does not contain both compartments.
        for threshold in (90, 155):
            shapes.extend(contours((r < threshold) & (np.abs(r-b) < 18)))
    for c in shapes:
        x, y, w, h = cv2.boundingRect(c)
        if min(w,h) < 8 or not (.28 < w/h < 3.6):
            continue
        clipped = x == 0 or y == 0 or x+w >= mask.shape[1] or y+h >= mask.shape[0]
        if clipped and not overhead:
            continue
        occupancy = cv2.contourArea(c)/(w*h)
        if overhead:
            if occupancy < .36:
                continue
            uv = cv2.convexHull(c).reshape(-1,2) + .5
        else:
            if not (.05 < w/mask.shape[1] < .35 and .54 < w/h < 2.65 and occupancy > .56):
                continue
            inside = np.zeros_like(mask)
            cv2.drawContours(inside,[c],0,1,-1)
            # Exclude the reflective handle on the front face in oblique views.
            inside[y+round(.65*h):] = 0
            bright = np.percentile(r[inside > 0], 80)
            i, j = np.where((inside > 0) & (r >= bright) & neutral)
            if i.size < .008*w*h:
                continue
            uv = np.c_[j+.5,i+.5]
        pts = _rim_points(cam, uv, table+RIM_HEIGHT)
        if pts is None:
            continue
        (cx,cy), (dw,dh), angle = cv2.minAreaRect(pts)
        short, long = sorted((dw,dh))
        if short < .067 or long > .31:
            continue
        center = np.array([cx,cy])
        if overhead:
            fullness = cv2.contourArea(cv2.convexHull(pts))/(dw*dh)
            if fullness < .84:
                continue
            if clipped:
                # A nearly complete opening is usable when the surrounding
                # body runs off the edge. Never bisect a cropped outer box.
                if not (.085 < short < .12 and .17 < long < .22):
                    continue
                fullness *= .65
            if short < .13 and .145 < long < .235:
                jaw_angle = np.deg2rad(angle + (90 if dh > dw else 0))
                score = fullness*np.exp(-((short-.103)/.034)**2-((long-.19)/.05)**2)
                yield score, np.r_[center, jaw_angle]
                continue
        if short < .15 or long < .18:
            continue
        # Nearly square outlines are ambiguous. Sample both directions on the
        # rim plane and look for the contrast of the divider between wells.
        a = np.deg2rad(angle)
        basis = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        s = np.linspace(-.41, .41, 24)
        grid = np.stack(np.meshgrid(s*dw, s*dh), axis=-1).reshape(-1, 2)
        sample = pixels(cam, np.c_[center + grid@basis, np.full(len(grid), table+RIM_HEIGHT)])
        uv = (sample.reshape(len(s), len(s), 2)-.5).astype('float32')
        patch = cv2.remap(rgb[:,:,0], uv, None, cv2.INTER_LINEAR)
        contrast = [np.std(patch.mean(axis=i)) for i in (0,1)]
        split = int(np.argmax((np.array(contrast) + 1.) * [dw, dh]))
        offset = .25 * (dw, dh)[split] * basis[split]
        jaw = basis[1-split]
        score = occupancy*np.exp(-((max(dw,dh)-.226)/.07)**2-((min(dw,dh)-.20)/.08)**2)
        score *= (max(contrast)+1)/(sum(contrast)+2)
        for sign in (-1,1):
            place = center + sign*offset
            yield score, np.r_[place, np.arctan2(jaw[1], jaw[0])]


def drainer(views, table, anchor):
    """Keep distinct, ranked openings across all front and wrist observations."""
    choices = []
    for cam in views:
        overhead = cam.camera_to_world[2, 2] < -.85
        for score, pose in _rack_view(cam, table, overhead):
            reach = np.linalg.norm(pose[:2]-anchor)
            if reach < .82 and score > .10:
                choices.append((score/(1+reach), pose))
    slots = []
    for _, pose in sorted(choices, key=lambda pair: -pair[0]):
        if all(np.linalg.norm(pose[:2]-s[:2]) > .05 for s in slots):
            slots.append(pose)
    return slots


def survey(views, initial_z, anchor):
    lid, lid_stereo = fused(views, cap, initial_z+LID_HEIGHT, anchor)
    pan, pan_stereo = fused(views, basin, initial_z, anchor)
    heights = []
    if lid_stereo:
        heights.append(lid[2]-LID_HEIGHT)
    if pan_stereo:
        heights.append(pan[2])
    table = float(np.median(heights)) if heights else initial_z
    if not pan_stereo:
        pan, _ = fused(views, basin, table, anchor)
    source = locate(views, table, anchor)
    rack = drainer(views, table, anchor)
    return table, source, None if pan is None else pan[:2], rack
