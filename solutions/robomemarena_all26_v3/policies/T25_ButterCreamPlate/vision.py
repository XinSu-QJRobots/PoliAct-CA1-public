"""RGB observations in local, metric horizontal charts. Coordinates are in metres."""
from dataclasses import dataclass
from itertools import combinations
import cv2
import numpy as np
from poliact.perception.rgb_geometry import (project_points, intersect_horizontal_plane,
                                              triangulate_point)

norm = np.linalg.norm


class Chart:
    def __init__(self, cam, xy, z, span, resolution=.001):
        self.cam = cam
        self.z = z
        self.res = resolution
        size = np.ceil(np.broadcast_to(span, 2) / resolution).astype(int)
        self.origin = np.array(xy) - size*resolution/2
        corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])*size
        uv, _ = project_points(cam, np.c_[self.xy(corners), [z]*4])
        self.H = cv2.getPerspectiveTransform(corners.astype('f'), uv.astype('f'))
        self.rgb = cv2.warpPerspective(cam.rgb, self.H, tuple(size),
                                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        self.hsv = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2HSV)
        self.gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)

    def xy(self, ij):
        return np.array(ij)*self.res + self.origin

    def pixel(self, xy):
        return (np.array(xy)-self.origin)/self.res

    def uv(self, xy):
        p = self.H @ np.r_[self.pixel(xy), 1.]
        return p[:2]/p[2]

    def distances(self, xy):
        v, u = np.ogrid[:self.gray.shape[0], :self.gray.shape[1]]
        x, y = self.pixel(xy)
        return np.hypot(u-x, v-y)*self.res


def view_center(cam, z):
    h, w = cam.rgb.shape[:2]
    return intersect_horizontal_plane(cam, w/2, h/2, z)


@dataclass
class Ring:
    xy: np.ndarray
    r: float
    score: float
    chart: Chart

    def ray(self):
        return self.chart.cam, self.chart.uv(self.xy)

    def at(self, z):
        cam, uv = self.ray()
        pt = intersect_horizontal_plane(cam, *uv, z)
        cz = cam.camera_to_world[2, 3]
        return Ring(pt[:2], self.r*(cz-z)/(cz-self.chart.z), self.score, self.chart)


def rings(chart):
    scale = chart.res
    gray = cv2.GaussianBlur(chart.gray, (5, 5), 1)
    # Multiple circular boundaries on the striped lip give redundant evidence,
    # even if the cartons occlude the centre.
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.25,
                              minDist=.047/scale, param1=65, param2=28,
                              minRadius=int(.057/scale), maxRadius=int(.165/scale))
    guesses = [] if circles is None else list(circles[0][:45])
    h, s, v = cv2.split(chart.hsv)
    white = ((s < 66) & (v > 134)).astype('uint8')
    for c in cv2.findContours(white, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(c)*scale**2 < .006:
            continue
        (x, y), r = cv2.minEnclosingCircle(c)
        if .055 < r*scale < .168:
            guesses.append((x, y, r))
    ang = np.arange(128)*2*np.pi/128
    out = []
    for x, y, r in guesses:
        radial = np.linspace(.16, 1.19, 65)[:, None]*r
        def polar(im):
            return cv2.remap(im, (x+radial*np.cos(ang)).astype('f'),
                             (y+radial*np.sin(ang)).astype('f'), cv2.INTER_LINEAR)
        strips = polar(gray).astype(float)
        light = polar(white)[:50].mean()
        if light < .12:
            continue
        contrast = np.abs(strips[3:]-strips[:-3])
        edge = (contrast[27:] > 22).mean(axis=1)
        coverage = (contrast[30:].max(axis=0) > 28).mean()
        band = polar(((s > 48) & (s < 165) & ((h < 10) | (h > 168))).astype('uint8'))
        stripes = band[28:].mean(axis=1)
        score = 2*edge.max() + edge.mean() + coverage + light + 2*stripes.max() + 3*stripes.mean()
        if score > 1.8:
            out.append(Ring(chart.xy([x, y]), r*scale, float(score), chart))
    return sorted(out, key=lambda a: -a.score)


def choose_pair(detections):
    best, merit = None, -np.inf
    for a, b in combinations(detections, 2):
        if norm(a.xy-b.xy) < .82*(a.r+b.r):
            continue
        val = a.score+b.score - 1.7*abs(np.log(a.r/b.r))
        if val > merit:
            merit, best = val, [a, b]
    return best


def ring_match(a, others):
    best, merit = None, -np.inf
    for b in others:
        if a.chart.cam is b.chart.cam:
            continue
        pt, e, _ = triangulate_point([a.chart.cam, b.chart.cam], [a.ray()[1], b.ray()[1]])
        if not np.isfinite(pt).all() or e > .019 or abs(pt[2]-a.chart.z) > .16:
            continue
        ra, rb = a.at(pt[2]), b.at(pt[2])
        val = b.score - 100*e - 3*abs(np.log(ra.r/rb.r)) - 4*abs(pt[2]-a.chart.z)
        if val > merit:
            merit, best = val, pt
    return best


def label_support(rgb, name, loose=False):
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    # Warm red and gold print on the butter, blue on the silver cream wrapper.
    # The red ceramic stripes are much less saturated than the print.
    if name == 'butter':
        warm = (h < 34) | (h >= 168)
        # On its edge the narrow tan panel replaces most of the red face.
        panel = (h >= 22) & (h <= 34) & (s > 39) & (v > 42) & (v < 159)
        return panel | (warm & (v > (24 if loose else 38)) & (s > (92 if loose else 151)))
    return (h > 91) & (h < 138) & (s > (19 if loose else 32)) & (v > (25 if loose else 43))


def occupancy(chart, xy, radius):
    d = chart.distances(xy)
    w = np.clip((1.42-d/radius)*2., 0, 1)
    # Compare matched plate interiors, downweight the printed outer rings.
    c = label_support(chart.rgb, 'butter') | label_support(chart.rgb, 'cream')
    s = chart.hsv[:, :, 1]
    return float(((s > 40)*w*(d < .76*radius)).sum() + 2*(c*w).sum())*chart.res**2


@dataclass
class Box:
    xy: np.ndarray
    yaw: float
    length: float
    width: float
    score: float
    chart: Chart

    def uv(self, name):
        # A label stays on the top surface across camera baselines, whereas
        # the apparent centre of the silhouette shifts with the visible sides.
        mark = label_support(self.chart.rgb, name)
        y, x = np.nonzero(mark)
        q = self.chart.xy(np.c_[x, y]) - self.xy
        axis = np.array([np.cos(self.yaw), np.sin(self.yaw)])
        take = ((np.abs(q @ axis) < self.length*.52) &
                (np.abs(q @ [-axis[1], axis[0]]) < self.width*.54))
        if take.sum() > 35:
            return self.chart.uv(self.xy + q[take].mean(axis=0))
        return self.chart.uv(self.xy)


def boxes(chart, name, center, reach, loose=False):
    # Fit the whole outline, not just the coloured lettering at one end.
    # Use the same photometric tolerance for proposing and scoring a box.
    red = label_support(chart.rgb, 'butter', loose)
    blue = label_support(chart.rgb, 'cream', loose)
    label = red if name == 'butter' else blue
    gray = chart.gray
    m = chart.res
    local = chart.distances(center) < reach+.07
    valid = local & (gray > 0)
    if not np.any(valid):
        return []
    intensity = np.clip(np.percentile(gray[valid], 72)*.86, 101, 147)
    silhouette = (gray < intensity) | red | blue
    found = []
    for full in (True, False):
        mask = silhouette if full else label_support(chart.rgb, name, loose)
        k = max(3, round((.003 if full else .006)/m) | 1)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        closed = cv2.morphologyEx((valid & mask).astype('uint8'), cv2.MORPH_CLOSE, kern)
        k = max(3, round((.010 if full else .003)/m) | 1)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kern)
        for c in cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            (u, v), (l, w), angle = cv2.minAreaRect(c)
            if w > l:
                l, w, angle = w, l, angle+90
            xy = chart.xy([u, v])
            l, w = l*m, w*m
            if not (.019 < l < .112 and .008 < w < .064 and norm(xy-center) < reach):
                continue
            fill = cv2.contourArea(c)*m*m/(l*w)
            if fill < .33:
                continue
            blob = np.zeros_like(closed)
            cv2.drawContours(blob, [c], -1, 1, -1)
            a = np.count_nonzero(blob & label)*m*m
            other = np.count_nonzero(blob & (blue if name == 'butter' else red))*m*m
            if a < (.000024 if loose else .000085) or a < other*.42:
                continue
            if name == 'cream' and not loose and a < .00037:
                continue
            # Prefer compact silhouettes with the expected long edge. The hue
            # mask alone can separate two cartons that touch one another.
            score = np.sqrt(a)*fill*(1.65 if full else 1)
            score /= (1 + abs(l-.077)*21 + abs(w-.039)*12 + norm(xy-center)*2)
            found.append(Box(xy, np.deg2rad(angle % 180), l, w, score, chart))
    return sorted(found, key=lambda b: -b.score)


def box_match(a, b, name):
    if norm(a.xy-b.xy) > .055:
        return None
    pt, e, _ = triangulate_point([a.chart.cam, b.chart.cam], [a.uv(name), b.uv(name)])
    if e < .009 and abs(pt[2]-a.chart.z) < .055 and np.isfinite(pt).all():
        return pt
    return None
