"""Recall a demonstrated placement, then execute a measured transfer."""
import numpy as np
from poliact.runtime import EpisodeContext
from poliact.contracts import EpisodeEnded
from poliact.perception.geometry import top_down

from . import memory, tracking, vision
from .exchanges import TableView

ACTION_SPACE = 'joint_servo'


class LiveDisk:
    """Continue all disk tracks through the pickup, transport and descent."""

    def __init__(self, ctx, layout, index):
        self.layout = layout
        self.grid = TableView(layout)
        self.tracks = tracking.Tracks(layout.sites, layout.radius)
        self.index = index
        self.cursor = len(ctx.exec_frames) - 1
        self.recent = []

    def update(self, ctx, watch=None):
        displaced = False
        for f in ctx.exec_frames[self.cursor:]:
            area, _ = self.grid.measure(f)
            self.tracks.update(f.ref.time_s, self.grid.peaks(area))
            if self.tracks.seen[self.index]:
                position = self.tracks.xy[self.index].copy()
                if watch is not None and np.linalg.norm(position-watch) > .55*self.layout.radius:
                    displaced = True
                self.recent.append(position)
                self.recent = self.recent[-3:]
            else:
                self.recent.clear()
            self.cursor += 1
        return displaced

    def settled(self, ctx, wait=24):
        for tick in range(wait + 1):
            self.update(ctx)
            if len(self.recent) == 3:
                centre = np.mean(self.recent, axis=0)
                if np.max(np.linalg.norm(self.recent - centre, axis=1)) < .23*self.layout.radius:
                    first = self.layout.sites[self.index]
                    if np.linalg.norm(centre - first) < self.grid.pitch:
                        return first
                    return centre
            if tick < wait:
                ctx.hold(1, gripper=-1)
        return None

    def under_cube(self, ctx, target):
        # Latch displacement even if a subsequent occlusion erases the peak.
        if self.update(ctx, watch=target):
            return False
        # Test the outer annulus independently of the size of the cube.
        u, v = self.grid.index(target)
        cover = np.maximum.reduce([self.grid.coverage(c) for c in ctx.current.cameras.values()])
        y, x = np.where(cover > .5)
        dx, dy = x-u, y-v
        r = np.hypot(dx, dy) * self.grid.pitch / self.layout.radius
        rim = (r > .58) & (r < 1.09)
        angles = np.sort(np.arctan2(dy[rim], dx[rim]))
        if len(angles) < 6:
            return False
        span = 2*np.pi - np.diff(np.r_[angles, angles[0] + 2*np.pi]).max()
        return span > .85*np.pi


def observe_cube(ctx, color, table, opening):
    for tick in range(4):
        if tick:
            ctx.hold(1, gripper=1)
        source = vision.cube_pose(ctx.current, color, table, opening)
        if source is not None:
            return source
    return None


def attached(ctx, color, size):
    for tick in range(5):
        if tick:
            ctx.hold(1, gripper=-1)
        if (ctx.current.fingers_m.sum() > .5*size and
                memory.carrying(ctx.current, color, size, check_surface=tick >= 2)):
            return True
    return False


def transfer(ctx, cube, disk, color):
    yaw = cube.yaw
    table = disk.layout.table
    size = cube.side
    high = table + 3 * size
    opening = ctx.current.fingers_m.sum()

    def move(xy, z, grip, slow=False):
        ctx.move(np.r_[xy, z], top_down(yaw), gripper=grip, max_ticks=85,
                 tolerance_m=.003 if slow else .005,
                 max_step_m=.012 if slow else .024)

    for attempt in range(2):
        move(cube.xy, high + attempt*size, 1)
        source = observe_cube(ctx, color, table, opening)
        if source is None:
            continue
        if np.linalg.norm(source.xy - cube.xy) > .5*size:
            cube = source
            continue
        cube = source
        move(cube.xy, cube.top - size/2, 1, True)
        ctx.hold(10, gripper=-1)
        move(cube.xy, high, -1, True)
        if attached(ctx, color, size):
            break
        if ctx.current.fingers_m.sum() > .5*size:
            move(cube.xy, high+size, -1)
            if attached(ctx, color, size):
                break
            return 'uncertain lift'
        ctx.hold(7, gripper=1)
    else:
        return 'reacquire'

    # Keep a transport and release allowance for a fresh approach. A wider
    # view helps after target occlusion. Increase the release gap slightly
    # after a blocked rim inspection to expose more of the marker.
    blocked = 0
    for attempt in range(5):
        last = attempt == 4 or ctx.current.steps_left < 145
        wait = min(32, max(0, ctx.current.steps_left - (65 if last else 145)))
        target = disk.settled(ctx, wait)
        if target is None:
            if last:
                break
            move(ctx.current.tcp[:2], high + (1 + attempt % 2)*size, -1)
            continue
        move(target, high, -1)
        fresh = disk.settled(ctx, min(16, max(0, ctx.current.steps_left-55)))
        if fresh is None:
            continue
        # Re-centre at clearance height on the newest measurement, including
        # on the last attempt. The old hover point is not a release target.
        if np.linalg.norm(fresh - target) > .25*disk.layout.radius:
            move(fresh, high, -1)
            fresh = disk.settled(ctx, min(12, max(0, ctx.current.steps_left-50)))
            if fresh is None:
                continue
        if not attached(ctx, color, size):
            if ctx.current.fingers_m.sum() < .5*size:
                ctx.hold(7, gripper=1)
                return 'reacquire'
            move(fresh, high+size, -1)
            continue
        z = disk.layout.surface + (.5 + .1*min(blocked, 3))*size
        move(fresh, z, -1, True)
        ctx.hold(2, gripper=-1)
        if not disk.under_cube(ctx, fresh):
            move(fresh, high, -1, True)
            blocked += 1
            yaw = cube.yaw + (-1)**blocked * .25
            continue
        ctx.hold(10, gripper=1)
        move(fresh, high, 1, True)
        if ctx.current.fingers_m.sum() < .9*opening or memory.carrying(ctx.current, color, size):
            ctx.hold(5, gripper=1)
        placed = observe_cube(ctx, color, table, opening)
        if placed is not None and np.linalg.norm(placed.xy-fresh) < .5*disk.layout.radius:
            return 'placement observed after retreat'
        return 'reacquire'
    return 'no confirmed release location'


def solve(ctx):
    video = ctx.demo_frames
    spec = memory.instruction(ctx.current.goal)
    if not video or spec is None:
        return 'missing demonstration or unclear instruction'
    color, ordinal = spec
    ctx.enable_motion_recovery()
    for tick in range(6):
        if tick:
            ctx.hold(1, gripper=1)
        support = ctx.perception.estimate_support(ctx.current)
        if support is not None:
            break
    else:
        return 'unobserved support'
    table = support['center'][2]
    opening = ctx.current.fingers_m.sum()
    events = memory.releases(video, color, table)
    if not events:
        return 'no observed carry'
    remembered = None
    # Retry missing views, then change parallax at a measured safe height.
    for view in range(3):
        if view:
            if ctx.current.steps_left < 180:
                break
            centre = support['center'][:2]
            xy = .5*(centre + ctx.current.tcp[:2]) + [0, (-1)**view * opening]
            z = table + 4*opening
            if ctx.current.tcp[2] < z:
                ctx.move(np.r_[ctx.current.tcp[:2], z], gripper=1, max_ticks=55)
            ctx.move(np.r_[xy, z], top_down(), gripper=1, max_ticks=65)
        if remembered is None:
            initial, layout = vision.boundary_layout(video, ctx.current, table)
            if layout is None:
                continue
            observed = vision.cube_pose(ctx.current, color, table, opening)
            origin = ctx.current.tcp[:2] if observed is None else observed.xy
            result = tracking.recall(video, layout, events, ordinal, initial, origin=origin)
            if result is None:
                continue
            chosen, placements, pairs = result
            remembered = layout.sites.copy()
            ctx.log('recall', color=color, placements=placements, pairs=pairs, chosen=chosen)
        for tick in range(4):
            if tick:
                ctx.hold(1, gripper=1)
            live = vision.measure_layout(ctx.current, table)
            source = vision.cube_pose(ctx.current, color, table, opening)
            if source is None or live is None:
                continue
            final_view = view == 2 or ctx.current.steps_left < 235
            index = tracking.live_match(remembered, chosen, live, final=final_view)
            if index is None:
                continue
            disk = LiveDisk(ctx, live, index)
            result = transfer(ctx, source, disk, color)
            if result != 'reacquire':
                return result
            disk.update(ctx)
            remembered, chosen = disk.tracks.xy.copy(), index
            break
    return 'no confirmed live match'


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    try:
        with ctx.control_deadline(ctx.current.max_steps):
            result = solve(ctx)
    except EpisodeEnded:
        result = 'episode ended'
    return {'summary': ctx.summary(), 'result': result}
