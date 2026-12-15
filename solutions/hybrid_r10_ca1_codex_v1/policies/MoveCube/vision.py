"""Calibrated tabletop measurements and demonstration-to-tool correspondence."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from poliact.contracts import NeedObservation


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def left(u):
    return np.array([-u[1], u[0]])


def angle(u):
    return np.arctan2(u[1], u[0])


def direction(a):
    return np.array([np.cos(a), np.sin(a)])


def wrap(a, period=2*np.pi):
    return (a + period/2) % period - period/2


def middle(p):
    return (p.min(0) + p.max(0)) / 2


def axis(q):
    return np.linalg.eigh(np.cov(q[:, :2].T))[1][:, -1]


def sphere(q):
    x = np.linalg.lstsq(np.c_[2*q, np.ones(len(q))], (q*q).sum(1), rcond=None)[0]
    return x[:3], np.sqrt(max(0., x[3]+x[:3]@x[:3]))


def clusters(p, min_size=10):
    if len(p) < min_size:
        return []
    tree = cKDTree(p[:, :2])
    graph = tree.sparse_distance_matrix(tree, .010, output_type='coo_matrix')
    _, labels = connected_components(graph, directed=False)
    ns = np.bincount(labels)
    return [p[labels == j] for j in np.argsort(-ns) if ns[j] >= min_size]


def cloud(cam, mask):
    y, x = np.nonzero(mask)
    k, t = cam.intrinsics, cam.camera_to_world
    rays = np.column_stack(((x+.5-k[0, 2])/k[0, 0], (y+.5-k[1, 2])/k[1, 1], np.ones(len(x))))
    # Depth samples are truncated to mm. Backproject at pixel and bin centres.
    points = (rays*(cam.depth_m[y, x, None]+.0005)) @ t[:3, :3].T + t[:3, 3]
    points[cam.depth_m[y, x] <= 0] = np.nan
    return points


def masks(cam):
    h, s, v = cv2.split(cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2HSV))
    # Broad opponent-colour proposals overlap. Validate identity by geometry.
    r, g, b = cv2.split(cam.rgb.astype(np.float32))
    warm = (r > g) & (g > b)
    return dict(cube=(r > 1.42*np.maximum(g, b)) & (abs(g-b) < .12*r),
                ring=(b > 1.12*g) & (r > 1.12*g),
                handle=(g > 1.34*r) & (b > 1.34*r) & (abs(g-b) < .10*g),
                shaft=(s < 50) & (v > 72),
                head=warm & (g < .81*r) & (b > .47*r) & (b < .68*r) & (b > .75*g),
                bar=warm & (b <= .48*r) & (b > .26*r) & (g < .62*r),
                ball=warm & (g > .70*r) & (b < .55*g),
                ramp=(b > 1.08*g) & (g > 1.3*r) & (b < 1.4*g),
                cue=(b > g) & (g > 1.06*r) & (g < 1.31*r) & (s > 31),
                wood=warm & (g > .72*r) & (g < .92*r) & (b > .52*r) & (b < .73*r))


def measure(frame, key, views=('front', 'wrist')):
    return np.vstack([cloud(frame.cameras[v], masks(frame.cameras[v])[key]) for v in views])


def cube_pose(q):
    if len(q) < 9:
        raise NeedObservation('cube not visible')
    top = q[q[:, 2] > np.percentile(q[:, 2], 93)-.0025]
    if len(top) < 8:
        top = q
    center, size, yaw = cv2.minAreaRect(top[:, :2].astype(np.float32))
    return np.array(center), np.radians(yaw), np.median(top[:, 2]), np.mean(size)


@dataclass
class Tool:
    kind: str
    grip: np.ndarray
    u: np.ndarray
    length: float = 0.
    side: float = 0.
    radius: float = 0.
    pivot: np.ndarray = None
    height: float = 0.


def chroma(rgb):
    linear = rgb.astype(np.float32)
    return linear/np.maximum(1., linear.sum(-1, keepdims=True))


def cube_points(frame, scene):
    # Learn foreground chromaticity from the measured top surface. This keeps
    # feedback usable even when the default red proposal failed at setup.
    views = []
    for cam in frame.cameras.values():
        dist = np.linalg.norm(chroma(cam.rgb)-scene.cube_color, axis=2)
        views.append(cloud(cam, dist < .11))
    return np.vstack(views)


def cube_score(q):
    center, _, height, side = cube_pose(q)
    # Equal dimensions, a level top and a size compatible with the task cube.
    top = q[abs(q[:, 2]-height) < .0025]
    if len(top) < 5 or side < .005:
        return np.inf
    w, h = cv2.minAreaRect(top[:, :2].astype(np.float32))[1]
    return (abs(side-height)+abs(w-h))/side + .15*(1-len(top)/len(q))


def marker_fit(q, scale):
    # Fit the outer boundary, including when only an arc of the ring is seen.
    xy = q[:, :2].astype(np.float32)
    hull = cv2.convexHull(xy).reshape(-1, 2)
    if len(hull) < 5:
        return np.inf, None
    fit = np.linalg.lstsq(np.c_[2*hull, np.ones(len(hull))], (hull*hull).sum(1), rcond=None)[0]
    center = fit[:2]
    radial = np.linalg.norm(hull-center, axis=1)
    r = np.median(radial)
    if r < .3*scale or r > 1.7*scale:
        return np.inf, None
    theta = np.sort(np.arctan2(*(hull-center).T))
    gap = np.diff(np.r_[theta, theta[0]+2*np.pi]).max()
    if gap > 1.25*np.pi:
        return np.inf, None
    # A circle fitted to four corners alone is not evidence of a round rim.
    area = cv2.contourArea(hull)
    fraction = area/(np.pi*r*r)
    expected = 1-(gap-np.sin(gap))/(2*np.pi)
    score = (abs(fraction-expected) + np.std(radial)/r + np.ptp(q[:, 2])/scale)
    return score, center


def handheld(handle, shafts, heads):
    """Fit a signed shaft from the handle through the white stem to its working end."""
    grip = middle(handle[:, :2])
    a = axis(handle)
    delta = shafts[:, :2]-grip
    near = (np.abs(delta@left(a)) < .021) & (np.abs(delta@a) < .088)
    if near.sum() < 5:
        return
    if np.median(delta[near]@a) < 0:
        a = -a
    for reach in (.11, .34):
        line = (np.abs(delta@left(a)) < .018) & (delta@a > .023) & (delta@a < reach)
        if line.sum() < 5:
            return
        vec = delta[line]
        a = unit(vec.T @ (vec@a))
    basis = np.stack([a, left(a)], axis=1)
    hu = handle[:, :2]@basis
    grip = basis@middle(hu)
    d = (heads[:, :2]-grip)@basis
    # Associate the coloured working end by distance to the white stem.
    length = np.percentile(delta[line]@a, 98)
    parts = clusters(heads[d[:, 0] > .04], 6)
    if not parts:
        return
    def distance(q):
        t = (q[:, :2]-grip)@basis
        return np.min(np.linalg.norm(t-[length, 0], axis=1))
    q = min(parts, key=distance)
    uv = (q[:, :2]-grip)@basis
    pos, r = sphere(q)
    span = np.ptp(uv, axis=0)
    residual = np.std(np.linalg.norm(q-pos, axis=1))
    if (.5*r < min(span) and max(span) < 2.5*r and residual < .12*r
            and pos[2] > .55*r and q[:, 2].max() > pos[2]+.7*r):
        tip = (pos[:2]-grip)@basis
        return Tool('poke', grip, a, tip[0], tip[1], r)
    # Tray floor points are low and the walls span both sides of the stem.
    low_floor = np.median(q[:, 2]) < .55*np.percentile(q[:, 2], 95)
    if low_floor or abs(middle(uv)[1]) < .22*span[1]:
        return Tool('scoop', grip, a, uv[:, 0].max(), middle(uv)[1])
    sign = np.sign(middle(uv)[1])
    edge = np.max(sign*uv[:, 1])
    return Tool('hook', grip, a, uv[:, 0].max()-.06*edge, sign*edge*.57)


def rail(cue, wood):
    if len(cue) < 12 or len(wood) < 18:
        return
    height = np.percentile(cue[:, 2], 98)
    knob = cue[cue[:, 2] > .96*height]
    if len(knob) < 6 or height < 1.45*np.median(wood[:, 2]):
        return
    g = middle(knob[:, :2])
    a = axis(wood)
    if (wood[:, :2].mean(0)-g)@a < 0:
        a = -a
    width = np.ptp((knob[:, :2]-g)@left(a))
    wing = cue[(cue[:, 2] < .6*height) & (np.abs((cue[:, :2]-g)@left(a)) > .65*width)]
    if len(wing) < 6:
        return
    pivot = g+a*((middle(wing[:, :2])-g)@a)
    return Tool('cue', g, a, np.max((wood[:, :2]-g)@a)+.5*width, pivot=pivot, height=height)


class Scene:
    def __init__(self, frame):
        views = list(frame.cameras.values())
        xyz = [cloud(c, np.ones_like(c.depth_m, bool)) for c in views]
        labels = [masks(c) for c in views]
        # The broad horizontal support dominates the height histogram.
        points = np.vstack(xyz)
        z = points[np.isfinite(points[:, 2]), 2]
        bins, counts = np.unique(np.rint(z*500), return_counts=True)
        mode = bins[counts.argmax()]/500
        self.table = np.median(z[abs(z-mode) < .002])
        points[:, 2] -= self.table
        valid = (points[:, 2] > .002) & (points[:, 2] < .24)

        def get(key, low=.002, high=.055):
            mask = np.concatenate([m[key].ravel() for m in labels])
            return points[mask & (points[:, 2] > low) & (points[:, 2] < high)]

        # Use shape and elevation to resolve overlapping colour proposals.
        red = clusters(get('cube', .003, .10))
        if not red or min(map(cube_score, red)) > .82:
            red = clusters(points[valid & (points[:, 2] > .012)])
        if not red:
            raise NeedObservation('cube required')
        block = min(red, key=cube_score)
        if cube_score(block) > .82:
            raise NeedObservation('unclear cube geometry')
        self.cube, self.yaw, self.height, _ = cube_pose(block)
        central = (np.linalg.norm(points[:, :2]-self.cube, axis=1) < .45*self.height)
        central &= abs(points[:, 2]-self.height) < .003
        rgb = np.vstack([c.rgb.reshape(-1, 3) for c in views])
        if not central.any():
            raise NeedObservation('cube surface unavailable')
        self.cube_color = np.median(chroma(rgb[central]), axis=0)
        # Only the actual cube surface is exempt from path clearance.
        coords = (points[:, :2]-self.cube) @ np.stack([direction(self.yaw), left(direction(self.yaw))], axis=1)
        cube_mask = (np.max(abs(coords), axis=1) < .54*self.height) & (points[:, 2] < 1.08*self.height)
        cube_mask &= np.linalg.norm(chroma(rgb)-self.cube_color, axis=1) < .13
        keep = valid & ~cube_mask
        self.obstacles = points[keep]
        self.tool_surface = np.concatenate([(m['handle'] | m['shaft'] | m['head']).ravel() for m in labels])[keep]
        purple = clusters(get('ring', 0., self.height*.55))
        candidates = [marker_fit(q, self.height) for q in purple]
        if not candidates or min(score for score, _ in candidates) > .4:
            # Keep partial colour evidence and require stronger shape evidence
            # for a marker proposed by geometry alone.
            for q in clusters(points[valid], 18):
                if np.percentile(q[:, 2], 96) < .48*self.height:
                    score, center = marker_fit(q, self.height)
                    candidates.append((score+.09, center))
        score, goal = min(candidates, key=lambda x: x[0], default=(np.inf, None))
        if score > .46:
            raise NeedObservation('no reliable circular marker')
        self.goal = goal
        self.travel = unit(self.goal-self.cube)
        self.ramp = get('ramp', .002, .24)
        size = self.height
        stem, head = get('shaft', .08*size, size), get('head', .03*size, 2*size)
        self.tools = []
        for p in clusters(get('handle', .08*size, size), 15):
            t = handheld(p, stem, head)
            if t:
                self.tools.append(t)
        rods = clusters(get('wood', .18*size, 2*size), 15)
        metal = get('cue', .12*size, 6*size)
        for rod in rods:
            if np.linalg.norm(np.ptp(rod[:, :2], axis=0)) < 2*size:
                continue
            body = metal[cKDTree(rod[:, :2]).query(metal[:, :2])[0] < size]
            cue = rail(body, rod)
            if cue:
                self.tools.append(cue)
        for p in clusters(get('ball', .005, .08), 15):
            pos, r = sphere(p)
            if .012 < r < .04 and abs(pos[2]-r) < .007:
                self.tools.append(Tool('ball', pos[:2], np.array([1., 0.]), radius=r))
        for p in clusters(get('bar', .004, .026), 40):
            if np.linalg.norm(np.ptp(p[:, :2], axis=0)) > .12:
                self.tools.append(Tool('bar', middle(p[:, :2]), axis(p),
                                       length=np.ptp(p[:, :2]@axis(p)), height=np.percentile(p[:, 2], 95)))
        self.selected = {}
        self.needs_confirmation = False
        self.hand = frame.tcp[:2]

    def tool(self, kind, reference=None, prior=()):
        if kind in self.selected:
            return self.selected[kind]
        if reference is None:
            reference = getattr(self, 'reference', None)
        choices = [t for t in self.tools if t.kind == kind]
        if len(choices) == 1:
            return choices[0]
        if choices and reference is not None:
            def dimensions(t):
                return np.array([2*t.radius, t.length, abs(t.side), t.height])

            def score(t):
                measurements = [dimensions(t)]
                for scene in prior:
                    matches = [p for p in scene.tools if p.kind == kind and np.linalg.norm(p.grip-t.grip) < .5*self.height]
                    if len(matches) == 1:
                        measurements.append(dimensions(matches[0]))
                difference = np.linalg.norm(np.median(measurements, axis=0)-dimensions(reference))
                # For equivalent implements prefer more corroboration and
                # room to approach; finally minimize travel from the hand.
                room = min([np.linalg.norm(p.grip-t.grip) for p in self.tools if p is not t]+[.2])
                return difference, -len(measurements), -room, np.linalg.norm(self.hand-t.grip), angle(t.grip-self.hand)

            choices.sort(key=score)
            if score(choices[1])[0]-score(choices[0])[0] < .1*self.height:
                self.needs_confirmation = any(-score(t)[1] < 2 for t in choices[:2])
            self.selected[kind] = choices[0]
            return choices[0]
        raise NeedObservation('no visible '+kind)


def demonstration(frames):
    """Match a sustained grasp to initial geometry, regardless of prior empty closures."""
    for j in np.unique(np.linspace(0, len(frames)-1, 17).astype(int)):
        try:
            return identify(Scene(frames[j]), frames)
        except NeedObservation:
            continue
    raise NeedObservation('unresolved demonstration')


def identify(scene, frames):
    tcp = np.array([f.tcp[:3] for f in frames])
    widths = np.array([f.fingers_m.sum() for f in frames])
    holding = (widths > .007) & (widths < .97*widths.max())
    stable = holding & np.roll(holding, -1) & (abs(widths-np.roll(widths, -1)) < .003)
    stable[-1] = False
    matches = []
    for t in scene.tools:
        z = .82*t.height if t.kind == 'cue' else t.radius or .017
        diff = tcp[:, :2]-t.grip
        if t.kind == 'bar':
            diff -= np.clip(diff@t.u, -.085, .085)[:, None]*t.u
        # At sparse cadence the first stable sample can already be above the
        # grasp site. Preserve planar association through a vertical lift.
        distance = np.hypot(np.linalg.norm(diff, axis=1), .35*(tcp[:, 2]-scene.table-z))
        if stable.any():
            best = np.min(distance[stable])
            if best < scene.height:
                matches.append((best, t))
    if matches:
        picked = min(matches, key=lambda x: x[0])[1]
        return picked.kind, picked
    # For direct manipulation require the demonstrated cube interaction itself.
    rel = tcp[:, :2]-scene.cube
    near = np.linalg.norm(rel, axis=1) < scene.height
    low = tcp[:, 2] < scene.table+1.4*scene.height
    if (near & stable & low).any() and (stable & ~low).any():
        return 'carry', None
    contact = near & low & (widths < .006)
    if contact.any() and np.ptp((rel@scene.travel)[low & (widths < .006)]) > scene.height:
        return 'push', None
    raise NeedObservation('unresolved demonstration')


def method(frames):
    return demonstration(frames)[0]
