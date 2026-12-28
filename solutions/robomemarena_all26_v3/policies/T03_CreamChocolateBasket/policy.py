"""Ordered tabletop transfers with episode-local memory of the first receptacle."""
from dataclasses import replace
import numpy as np
import cv2
from poliact.runtime import EpisodeContext
from poliact.contracts import NeedObservation, EpisodeEnded
from poliact.control.visual_servo import descend_until_contact
from poliact.perception.rgb_geometry import project_points
from .vision import axial, unit, center_ray, stereo, carton_plane, detect, select, interior, label_mask

ACTION_SPACE = 'ee_pose'
OPEN, CLOSED = 1, -1


def nearby(angle, reference):
    return reference + axial(angle - reference)


def bounded(vec, length):
    return vec * min(1., length / max(1e-8, np.linalg.norm(vec)))


def choose_bin(bins, source, other, home):
    def cost(b):
        travel = np.linalg.norm(b.xy - home) + .6 * b.distance(source)
        if other is not None:
            travel += .4 * b.distance(other)
        return travel - .115 * b.score - .65 * min(.18, b.width)
    return min(bins, key=cost)


def landing(basket, item, first_xy=None):
    """Split the long dimension, leaving a corridor for vertical finger withdrawal."""
    # Square cuffs permit either split. Minimize rotation, then retain that split.
    cross = basket.angle + np.pi / 2
    if first_xy is None:
        normal = item.angle + np.pi / 2
        split = min((basket.angle, cross), key=lambda a: abs(axial(a - normal)))
    else:
        split = max((basket.angle, cross), key=lambda a: abs((first_xy - basket.xy) @ unit(a)))
    axis = unit(split)
    offset = np.clip(min(basket.length, basket.width) * .163, .024, .028)
    if first_xy is None:
        sign = 1 if (basket.xy - item.xy) @ axis >= 0 else -1
    else:
        sign = 1 if (first_xy - basket.xy) @ axis < 0 else -1
    return basket.xy + sign * offset * axis, split


def hand_patch(obs):
    cam = obs.cameras['wrist']
    p = obs.tcp[:3].copy()
    p[2] -= .012
    uv, z = project_points(cam, np.asarray([p]))
    x, y = np.rint(uv[0]).astype(int)
    h, w = cam.rgb.shape[:2]
    if z[0] <= 0 or not (0 <= x < w and 0 <= y < h):
        return None
    r = max(6, int(.067 * min(h, w)))
    return cam.rgb[max(0, y-r):y+r, max(0, x-r):x+r].copy()


def lift_evidence(before, obs, item):
    after = hand_patch(obs)
    if before is not None and after is not None:
        a, b = [cv2.resize(p, (40, 40)).astype(float) for p in (before, after)]
        delta = np.mean(np.abs(a - b))
        label = label_mask(b, item.kind).mean()
        if label > .085 or (delta > 12 and label > .025):
            return True
    cam = obs.cameras['front']
    candidates = detect(cam, obs.tcp[:2], obs.tcp[2] - item.height / 2, (item.kind,), .103,
                        {item.kind: item.height / 2})
    return any(np.linalg.norm(t.xy - obs.tcp[:2]) < .048 and t.score > 1.85 for t in candidates)


class Transfer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.start = self.tcp.copy()
        self.yaw0 = float(self.start[5])
        self.yaw = self.yaw0
        self.table = None
        self.center = self.start[:2].copy()
        self.basket = None
        self.first_xy = None
        self.rims = []
        self.sources = {}
        self.releases = {}
        self.limit = min(self.obs.max_steps or 2500, 2480)

    @property
    def obs(self):
        return self.ctx.current

    @property
    def tcp(self):
        return np.asarray(self.obs.tcp)

    @property
    def gap(self):
        return float(np.abs(self.obs.fingers_m).sum())

    @property
    def reserve(self):
        return self.limit - self.obs.ref.step

    @property
    def clear(self):
        rim = self.basket.height if self.basket is not None else .12
        return self.table + max(.231, rim + .126)

    def move(self, xy, z, grip=OPEN, yaw=None, fine=False, ticks=68):
        if yaw is not None:
            self.yaw = yaw
        point = np.array([*xy, z])
        try:
            self.ctx.move(point, [np.pi, 0., self.yaw], gripper=grip,
                          tolerance_m=.004 if fine else .013, max_ticks=ticks,
                          max_step_m=.014 if fine else .041,
                          rotation_tolerance_rad=.045 if fine else .078)
        except NeedObservation:
            pass
        return np.linalg.norm(self.tcp[:3] - point) < (.013 if fine else .024)

    def rise(self, grip=OPEN):
        if self.tcp[2] < self.clear - .01:
            self.move(self.tcp[:2].copy(), self.clear, grip)
        return self.tcp[2] >= self.clear - .03

    def survey(self, retry=0):
        """Use independent overhead views and an arm-clear front view even on partial scenes."""
        front = self.obs.cameras['front']
        cams = [self.obs.cameras['wrist']] if self.table is None else []
        if self.table is None:
            z0 = self.start[2] - .24
            basis = center_ray(front, z0, .58)
            if basis is not None:
                self.center += bounded(basis - self.center, .165)
            survey_z = self.start[2] + .049
            self.move(self.start[:2], survey_z)
        else:
            if not self.rise():
                raise NeedObservation('Unable to clear the rim')
            z0 = self.table
            survey_z = self.clear + .035
        phase = retry * np.pi / 3
        u = unit(phase)
        v = unit(phase + np.pi / 2)
        spans = [-.078 * u, .082 * u, .052 * u + .151 * v, .03 * u - .16 * v]
        points = []
        for i, shift in enumerate(spans):
            if self.reserve < 240:
                break
            focus = center_ray(self.obs.cameras['wrist'], self.table if self.table is not None else z0)
            bias = np.zeros(2) if focus is None else bounded(self.tcp[:2] - focus, .095)
            self.move(self.center + shift + bias, survey_z, yaw=self.yaw0, ticks=49)
            self.ctx.hold(2, OPEN)
            wrist = self.obs.cameras['wrist']
            if cams and i < 3:
                points.extend(stereo(cams[-1], wrist, min(survey_z, self.tcp[2])))
            cams.append(wrist)
        cams.append(self.obs.cameras['front'])
        estimate = carton_plane(cams, self.center, z0, np.asarray(points))
        if estimate is not None and abs(estimate - z0) < (.09 if self.table is None else .028):
            self.table = estimate
        elif self.table is None:
            self.table = z0
        views = [detect(cam, self.center, self.table) for cam in cams]
        bins, first, second = select(views, self.table, self.basket)
        if self.basket is not None:
            # Accept only small visual updates consistent with the remembered identity.
            b = bins[0]
            if b.distance(self.basket) < .033:
                self.basket = replace(self.basket, xy=.6 * self.basket.xy + .4 * b.xy)
        print('survey', round(self.table, 4), 'bins', [b.xy.round(3).tolist() for b in bins],
              'items', [None if t is None else t.xy.round(3).tolist() for t in (first, second)])
        return bins, first, second

    def observe(self, trial):
        """Accumulate stationary detections even when successive views are disjoint."""
        bins, cream, chocolate = self.survey(trial)
        for b in bins:
            self.rims = [old for old in self.rims if old.distance(b) > .075]
            self.rims.append(b)
        self.rims.sort(key=lambda b: -b.score)
        self.rims = self.rims[:2]
        current = {t.kind: t for t in (cream, chocolate) if t is not None}
        for kind, t in current.items():
            if kind not in self.releases:
                self.sources[kind] = t
        return current

    def overhead(self, basket, shift):
        focus = center_ray(self.obs.cameras['wrist'], self.table + basket.height)
        bias = bounded(self.tcp[:2] - focus, .082) if focus is not None else np.zeros(2)
        self.move(basket.xy + shift + bias, self.clear + .036, OPEN)
        self.ctx.hold(3, OPEN)
        return self.obs.cameras['wrist']

    def refine_bin(self, basket):
        # A centered view distinguishes a complete opening from a foreshortened
        # or cropped cuff. Associate only to the selected survey hypothesis.
        cam = self.overhead(basket, np.zeros(2))
        rims = detect(cam, basket.xy, self.table, ('basket',), .18)
        rims = [b for b in rims if b.distance(basket) < .055 and b.width > .124]
        if not rims:
            return basket
        rim = max(rims, key=lambda b: b.score - 16 * b.distance(basket))
        return replace(rim, xy=.85 * rim.xy + .15 * basket.xy)

    def refine(self, item):
        candidates = detect(self.obs.cameras['wrist'], item.xy, self.table,
                            (item.kind,), .145, {item.kind: item.height})
        candidates = [c for c in candidates if c.distance(item) < .050]
        if not candidates:
            return item
        best = max(candidates, key=lambda c: c.score - 23 * c.distance(item))
        a = best.angle if best.length / best.width > 1.16 else item.angle
        return replace(best, xy=.83 * best.xy + .17 * item.xy, angle=a)

    def descend(self, z, grip):
        descend_until_contact(self.ctx, z, rpy=[np.pi, 0., self.yaw], gripper=grip,
                              step_z_m=.012, stall_tol_m=.0011, stall_count=4, max_steps=53)

    def free(self):
        self.ctx.hold(11, OPEN)
        if self.gap < .055:
            self.move(self.tcp[:2].copy(), self.tcp[2] + .016, OPEN, fine=True, ticks=14)
            self.ctx.hold(8, OPEN)
        self.rise()

    def pick(self, item, trial):
        if not self.rise():
            return None
        # The parallel fingers close along TCP X, normal to the long carton edge.
        yaw = nearby(item.angle + np.pi / 2, self.yaw0)
        self.move(item.xy, self.clear, yaw=yaw)
        self.ctx.hold(2, OPEN)
        item = self.refine(item)
        yaw = nearby(item.angle + np.pi / 2, self.yaw0) + (0., .13, -.14, .23)[trial % 4]
        pre = self.table + max(item.height + .074, .139)
        if np.linalg.norm(self.tcp[:2] - item.xy) > .047:
            return None
        self.move(item.xy, pre, yaw=yaw)
        self.ctx.hold(2, OPEN)
        item = self.refine(item)
        yaw = nearby(item.angle + np.pi / 2, yaw) + (0., .13, -.14, .23)[trial % 4]
        if not self.move(item.xy, pre, yaw=yaw, fine=True, ticks=42):
            return None
        before = hand_patch(self.obs)
        depth = max(.010, .47 * item.height - .003 * (trial % 2))
        self.descend(self.table + depth, OPEN)
        if self.tcp[2] > self.table + item.height + .014:
            return None
        self.ctx.hold(15, CLOSED)
        if self.gap < .012:
            return None
        if not self.rise(CLOSED):
            return None
        self.ctx.hold(3, CLOSED)
        if self.gap < .012 or not lift_evidence(before, self.obs, item):
            return None
        print('lift', item.kind, self.obs.ref.step, round(self.gap, 4))
        return item

    def place(self, item, basket):
        target, axis = landing(basket, item, self.first_xy)
        yaw = nearby(axis, self.yaw)
        if not self.rise(CLOSED):
            return False
        self.move(target, self.clear, CLOSED, yaw)
        if self.gap < .012 or np.linalg.norm(self.tcp[:2] - target) > .028:
            return False
        pre = self.table + max(basket.height + item.height * .65 + .032, .152)
        if not self.move(target, pre, CLOSED, fine=True, ticks=40) or self.gap < .012:
            return False
        # Stop as the base of the carton reaches the opening. Fully open fingers
        # would span the cuff at these off-center placements and hook the basket.
        self.descend(self.table + basket.height + .027, CLOSED)
        self.ctx.hold(3, CLOSED)
        if self.gap < .012 or np.linalg.norm(self.tcp[:2] - target) > .027:
            return False
        release = self.tcp[:2].copy()
        held_gap = self.gap
        self.free()
        if self.gap < max(.058, held_gap + .008):
            return False
        # An open hand after carrying the verified carton to the aperture is
        # physical evidence even when the visible face changes during settling.
        # Bind the destination before moving to any inspection viewpoint.
        self.releases[item.kind] = (basket, release)
        self.sources.pop(item.kind, None)
        self.basket = basket
        if item.kind == 'cream':
            self.first_xy = release
        self.ctx.hold(4, OPEN)
        # Center the optical axis inside the opening, where the cuff cannot hide
        # the labels. Angular offsets provide additional views if a carton tips.
        inside = []
        lateral = unit(basket.angle)
        for shift in (np.zeros(2), .043 * lateral, -.049 * lateral):
            camera = self.overhead(basket, shift)
            seen = detect(camera, basket.xy, self.table, (item.kind,), .145,
                          {item.kind: item.height + .014})
            inside.extend(t for t in seen if interior(t, basket, -.008)
                          and np.linalg.norm(t.xy - target) < .074)
            if inside:
                break
        if not inside:
            return self.check_release(item.kind)
        deposited = max(inside, key=lambda t: t.score - 26 * np.linalg.norm(t.xy - target))
        if item.kind == 'cream':
            self.first_xy = .65 * deposited.xy + .35 * target
        print('placed', item.kind, self.obs.ref.step, deposited.xy.round(3).tolist())
        return True

    def check_release(self, kind):
        """Check for a spill without interpreting occlusion as an empty basket."""
        destination, xy = self.releases[kind]
        visible = None
        if self.reserve > 350:
            try:
                visible = self.observe(1).get(kind)
            except NeedObservation:
                pass
        if (visible is not None and visible.score > 2.45 and
                not interior(visible, destination, .005)):
            # A fresh view positively locates a dropped carton outside. Retry
            # using that location while retaining the selected basket.
            self.sources[kind] = visible
            del self.releases[kind]
            if kind == 'cream':
                self.first_xy = None
            return False
        print('release inferred from grip and pose', kind, xy.round(3).tolist())
        return True

    def run(self):
        for kind in ('cream', 'chocolate'):
            attempts = 0
            for trial in range(4):
                if self.reserve < 195:
                    break
                try:
                    if trial or kind not in self.sources or (self.basket is None and not self.rims):
                        self.observe(trial)
                    source = self.sources.get(kind)
                    if source is None or (not self.rims and self.basket is None):
                        continue
                    basket = self.basket
                    if basket is None:
                        selected = choose_bin(self.rims, source, self.sources.get('chocolate'), self.start[:2])
                        basket = self.refine_bin(selected)
                    attempts += 1
                    held = self.pick(source, attempts - 1)
                    if held is not None and self.place(held, basket):
                        break
                except NeedObservation:
                    if kind in self.releases and self.check_release(kind):
                        break
                self.free()
            if kind not in self.releases:
                break


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    plan = Transfer(ctx)
    try:
        with ctx.control_deadline(plan.limit):
            plan.run()
    except (NeedObservation, EpisodeEnded):
        pass
    return {'summary': ctx.summary()}
