"""Pick one cube, count alternating observed activations, release, then stop."""
import re

import numpy as np
from numpy.linalg import norm
from scipy.spatial import cKDTree
from poliact.contracts import EpisodeEnded, NeedObservation
from poliact.control import act_with_recovery, press_contact
from poliact.perception.geometry import top_down
from poliact.runtime import EpisodeContext

from .vision import COLORS, button, cloud, cube, initial_rings, observe_rings, table, tops

ACTION_SPACE = 'joint_servo'


def normalized(goal):
    text = re.sub(r"\b(?:not|except|ignore|instead of|rather than)\s+(?:the\s+)?(?:\w+|\d+)", ' ', goal.lower())
    text = re.sub(r'\b(left|right)(?:most|hand|side|ward|wards)\b', r'\1', text)
    return re.sub(r'[\s-]+', ' ', text)


def instruction(goal):
    text = normalized(goal)
    words = re.findall(r'[a-z]+|\d+', text)
    numbers = ('zero one two three four five six seven eight nine ten eleven twelve '
               'thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty').split()
    values = {name: i for i, name in enumerate(numbers)}
    values.update(once=1, twice=2, thrice=3)
    colors, directions, counts = [], [], []
    for word, after in zip(words, words[1:] + ['']):
        if word in COLORS:
            colors.append((after in ('cube', 'block'), word))
        if word in ('left', 'right'):
            directions.append(word)
        if word in values or word.isdigit():
            n = int(word) if word.isdigit() else values[word]
            if n > 0:
                unit = after.rstrip('s') in ('time', 'cycle', 'round', 'swing', 'repetition', 'x')
                counts.append((unit or word in ('once', 'twice', 'thrice'), n))
    if not colors or not directions:
        raise NeedObservation('incomplete swing instruction')
    # A direct two-target trip without a repetition clause requests one pair.
    color = max(colors, key=lambda item: item[0])[1]
    reps = max(counts, key=lambda item: item[0], default=(False, 1))[1]
    # Keep clause boundaries so a leading 'first' cannot attach backwards.
    phrase = text
    start = re.search(r'\b(?:start(?:ing)?|begin(?:ning)?|first|initially)\b'
                      r'(?: (?!left\b|right\b)\w+){0,5} (left|right)\b', phrase)
    explicit = re.search(r'\b(left|right)(?: side)?(?: target| ring)? first\b', phrase)
    order = re.search(r'\b(left|right) to (?:left|right)\b', phrase)
    priority = explicit or start or order
    first = priority[1] if priority else directions[0]
    return color, int(first == 'right'), reps


class EmptyGrasp(NeedObservation):
    """The jaws have closed past the measured block width."""


def held(obs, width):
    if sum(obs.fingers_m) <= .55 * width:
        raise EmptyGrasp('empty gripper')
    if sum(obs.fingers_m) >= 1.4 * width:
        raise NeedObservation('fingers have not closed')


def measure(ctx, read, alternate, grip, yaw=0.):
    """Allow one change of viewpoint if a passive measurement is inconclusive."""
    try:
        return read(ctx.current)
    except NeedObservation:
        ctx.move(alternate, top_down(yaw), gripper=grip, max_ticks=28)
        return read(ctx.current)


def survey(ctx, color):
    floor = table(ctx)

    def resolve(obs):
        items = list(tops(obs, floor))
        return floor, cube(items, color), button(items), initial_rings(obs, floor)

    xyz = ctx.current.tcp[:3].copy()
    xyz[2] = floor + .82 * (xyz[2] - floor)
    return measure(ctx, resolve, xyz, 1)


def pick(ctx, floor, target, color):
    # Resolve the square modulo pi/2 and refine on approach from above.
    hover = floor + .13
    ctx.move([*target.xy, hover], top_down(target.yaw), gripper=1, max_ticks=80)
    t = measure(ctx, lambda a: cube(tops(a, floor), color, target.xy),
                [*target.xy, hover + .05], 1, target.yaw)
    yaw = t.yaw + np.round((target.yaw - t.yaw) / (np.pi / 2)) * (np.pi / 2)
    grip_z = floor + .48 * (t.z - floor)
    ctx.move([*t.xy, grip_z], top_down(yaw), gripper=1, max_step_m=.016,
             tolerance_m=.003, max_ticks=40)
    ctx.hold(7, -1)
    held(ctx.current, t.width)
    ctx.move([*t.xy, floor + .145], top_down(yaw), gripper=-1, max_step_m=.018, max_ticks=40)
    held(ctx.current, t.width)
    return t.width, grip_z


class Pursuit:
    """Only a stable, lit, nearby disk can complete the current half-cycle."""

    def __init__(self, rings, floor, side):
        self.xy = [r.xy for r in rings]
        self.templates = rings
        self.floor = floor
        self.side = side
        self.count = 0
        self.lit_since = None
        self.missing = 0

    def update(self, obs):
        s = self.side
        r = self.templates[s].radius
        seen = observe_rings(obs, self.floor, self.xy, self.templates,
                             reobserved=self.missing >= 3)
        for side, disk in enumerate(seen):
            if disk is not None:
                self.xy[side] = disk.center(self.templates[side].radius)
        hit = seen[s]
        if hit is None:
            self.lit_since = None
            self.missing += 1
            return False
        self.missing = 0
        center = self.xy[s]
        if norm(obs.tcp[:2] - center) >= r or hit.red <= .32:
            self.lit_since = None
            return False
        # Reject cumulative motion beyond localization noise over the dwell.
        if self.lit_since is None or norm(center - self.anchor) > .06 * r:
            self.lit_since = obs.ref.time_s
            self.anchor = center
            return False
        if obs.ref.time_s - self.lit_since < .1 - 1e-6:
            return False
        self.lit_since = None
        self.side = 1 - s
        self.count += 1
        return True

    def visit(self, ctx, width):
        start = ctx.current.ref.step
        for _ in range(150):
            a = ctx.current
            held(a, width)
            if self.update(a):
                return
            # Missing observations allow only a clearance maneuver. A fresh
            # footprint is required before pursuing the moving center again.
            if self.missing:
                if self.missing > 28:
                    raise NeedObservation('no visible target')
                # Center the wrist view over the last measured footprint. A
                # vertical lift alone can leave the arm on the front sightline.
                offset = a.cameras['wrist'].camera_to_world[:2, 3] - a.tcp[:2]
                aim = np.r_[self.xy[self.side] - offset, self.floor + .16]
            else:
                destination = self.xy[self.side]
                high = self.count == 0 and norm(a.tcp[:2] - destination) > .16
                aim = np.r_[destination, self.floor + (.145 if high else .09)]
            step = aim - a.tcp[:3]
            # The joint servo follows about 40% of a Cartesian increment
            # per tick. Brake near a disk to limit acceleration on reversal.
            speed = min(.042, (.28 + 6. * norm(step)) * a.control_dt)
            command = a.tcp[:3] + step * min(1., speed / max(norm(step), 1e-6))
            # Return toward neutral yaw at limited speed during the first transit.
            yaw = a.tcp[5] - np.clip(a.tcp[5], -.04, .04)
            act_with_recovery(ctx, np.r_[command, top_down(yaw), -1.], 'ee_pose')
        raise NeedObservation(f'visit stalled after step {start}')


def landing(obs, pursuit, cap, width):
    """Choose a short transfer to observed free support across the whole table."""
    end = pursuit.xy[1 - pursuit.side]
    other = pursuit.xy[pursuit.side]
    xyz = np.concatenate([cloud(c).reshape(-1, 3) for c in obs.cameras.values()])
    height = xyz[:, 2] - pursuit.floor
    surface = xyz[np.abs(height) < .0025, :2]
    obstacles = xyz[(height > .004) & (height < .12), :2]
    # Sample one measured location per half-cube cell without favoring the
    # high resolution wrist. Leave space for the open Panda fingers.
    cells = np.round((surface - end) / (.5 * width))
    _, indices = np.unique(cells, axis=0, return_index=True)
    xy = surface[indices]
    clearance = .06 + .15 * width
    free = cKDTree(obstacles).query(xy)[0] > clearance
    free &= norm(xy - cap.xy, axis=1) > clearance + cap.width
    for center, disk in zip(pursuit.xy, pursuit.templates):
        free &= norm(xy - center, axis=1) > clearance + disk.radius
    xy = xy[free]
    # Avoid a spurious extra visit along the path to the release.
    delta = xy - end
    ratio = np.clip((delta @ (other - end)) / (delta**2).sum(1), 0, 1)
    closest = end + ratio[:, None] * delta
    xy = xy[norm(closest - other, axis=1) > pursuit.templates[pursuit.side].radius + width]
    if len(xy):
        # Check coverage around the cube's footprint, including its corners.
        angle = np.arange(8) * np.pi / 4
        probes = xy[:, None] + .8 * width * np.stack((np.cos(angle), np.sin(angle)), axis=1)
        coverage = cKDTree(surface).query(probes)[0].max(1)
        xy = xy[coverage < .3 * width]
    if not len(xy):
        raise NeedObservation('no clear release site')
    cost = norm(xy - end, axis=1) + norm(xy - cap.xy, axis=1)
    return xy[np.argmin(cost)]


def finish(ctx, pursuit, cap, width, grip_z):
    placement = (r'\b(?:put|place|set|release|leave)\b[^,.]*?\b(?:on|onto|at) '
                 r'(?:the )?(?:target on the )?(left|right|final|last|second)\b')
    where = re.search(placement, normalized(ctx.current.goal))
    if where and (where[1] in ('final', 'last', 'second') or int(where[1] == 'right') == 1 - pursuit.side):
        patch = pursuit.xy[1-pursuit.side]
    else:
        view = [*pursuit.xy[1 - pursuit.side], pursuit.floor + .18]
        patch = measure(ctx, lambda a: landing(a, pursuit, cap, width), view, -1)
    z = pursuit.floor + .115
    ctx.move([*patch[:2], z], top_down(), gripper=-1, max_ticks=60)
    held(ctx.current, width)
    ctx.move([*patch[:2], grip_z + .009], top_down(), gripper=-1, max_step_m=.014, max_ticks=35)
    ctx.hold(7, 1)
    ctx.move([*patch[:2], z], top_down(), gripper=1, max_ticks=35)
    if sum(ctx.current.fingers_m) < width + .012:
        raise NeedObservation('fingers did not open')
    # The button is fixed. Move to a high vantage over its measured location
    # and ground its cap anew before committing to the single press.
    ctx.move([*cap.xy, z], top_down(), gripper=1, max_ticks=65)
    fresh = measure(ctx, lambda a: button(tops(a, pursuit.floor), cap.xy),
                    [*cap.xy, z + .06], 1)
    ctx.hold(6, -1)
    if sum(ctx.current.fingers_m) > .01:
        raise NeedObservation('press requires empty hand')
    press_contact(ctx, np.r_[fresh.xy, fresh.z], max_ticks=45, descent_step_m=.004)


def perform(ctx, pursuit, target, color, repetitions, cap):
    floor = pursuit.floor
    for attempt in range(3):
        try:
            width, grip_z = pick(ctx, floor, target, color)
            while pursuit.count < 2 * repetitions:
                pursuit.visit(ctx, width)
            finish(ctx, pursuit, cap, width, grip_z)
            return
        except EmptyGrasp:
            # A verified empty closure can follow a nudge or a drop.
            # Lift clear, let the cube settle and reacquire from RGB-D.
            # Preserve completed visits but discard incomplete dwell.
            a = ctx.current
            if attempt == 2 or a.max_steps - a.ref.step < 60:
                raise
            pursuit.lit_since = None
            pursuit.missing = 0
            ctx.move([*a.tcp[:2], floor + .145], top_down(a.tcp[5]),
                     gripper=-1, max_ticks=35)
            ctx.hold(5, 1)
            target = measure(ctx, lambda frame: cube(tops(frame, floor), color),
                             [*a.tcp[:2], floor + .23], 1)


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()
    obs = ctx.current
    color, side, repetitions = instruction(obs.goal)
    floor, target, cap, rings = survey(ctx, color)
    pursuit = Pursuit(rings, floor, side)
    try:
        with ctx.control_deadline(obs.max_steps):
            perform(ctx, pursuit, target, color, repetitions, cap)
    except EpisodeEnded:
        pass
    return {'summary': ctx.summary(), 'visits': pursuit.count}
