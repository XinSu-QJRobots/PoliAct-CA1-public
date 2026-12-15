"""Decode contacts in time order and calibrate the new rigid attachment."""
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from poliact.contracts import NeedObservation
from .board import Board, painted, active, cap_state
from .stick import Stick


def decode(frames, board, stick):
    """A crossing can pass directly over a marker. Learn only actual stops."""
    tcp = np.array([o.tcp for o in frames])
    tip = stick.tip(tcp)
    keys = list(board.dots)
    centers = np.array([board.dots[k] for k in keys])
    dist = cdist(tip[:, :2], centers[:, :2])
    near = dist.argmin(1)
    # The demonstration ends on the last dot. Estimate the drawing layer
    # from its low plateau to ignore transport and settling transients.
    layer = np.percentile(tip[:, 2], 10)
    low = abs(tip[:, 2] - layer) < board.radius
    visit = low & (dist.min(1) < board.radius)
    times = np.array([o.ref.time_s for o in frames])
    dt = np.maximum(np.diff(times), frames[0].control_dt / 2)
    speed = np.linalg.norm(np.diff(tip, axis=0), axis=1) / dt
    cruise = np.percentile(speed[low[1:]], 75) if low[1:].any() else 0.
    indices = np.flatnonzero(visit)
    breaks = (np.diff(indices) > 1) | (np.diff(near[indices]) != 0)
    path, heights = [], []
    for run in np.split(indices, np.flatnonzero(breaks) + 1):
        if not len(run):
            continue
        j = near[run[0]]
        key = keys[j]
        patch = board.patch(key)
        # An earlier activation may still be red on a return crossing.
        # Allow the visual event to straddle the sampled visit boundary.
        left = max(0, run[0] - 1)
        right = min(run[-1] + 3, len(frames))
        already_lit = left > 0 and painted(frames[left - 1], patch)
        lit = [] if already_lit else [i for i in range(left, right) if painted(frames[i], patch)]
        # Allow loss of the highlight through occlusion if there is a
        # stationary interval close to the center (including the final dot).
        still = run[1:][speed[run[:-1]] < .3 * cruise]
        still = still[dist[still, j] < .6 * board.radius]
        if not lit and not len(still) and run[-1] != len(frames) - 1:
            continue
        k = int(np.clip(lit[0], run[0], run[-1])) if lit else run[dist[run, j].argmin()]
        if not path or key != path[-1]:
            path.append(key)
            heights.append(tip[k, 2] - centers[j, 2])
    if not path:
        raise NeedObservation('No demonstrated contacts')
    return path, float(np.median(heights))


def match_grid(src, board, path):
    """Resolve index offsets using visible borders in both phases."""
    src_open, dst_open = src.open_edges(), board.open_edges()
    offsets = []
    for i, (m, n) in enumerate(zip(src.shape, board.shape)):
        possible = []
        for shift in range(1 - m, n):
            # Map a source index k to k+shift in the execution lattice.
            # A row outside the measured span requires an obscured border.
            if shift > 0 and not src_open[i, 0] or shift < 0 and not dst_open[i, 0]:
                continue
            if m + shift > n and not dst_open[i, 1] or m + shift < n and not src_open[i, 1]:
                continue
            possible.append(shift)
        offsets.append(possible)

    def midpoint(grid, borders):
        # Include the first unobservable row at a blind border when ranking
        # offsets. These virtual sites are never physical targets.
        return (np.array(grid.shape) - 1 + borders[:, 1] - borders[:, 0]) / 2

    expected = midpoint(board, dst_open) - midpoint(src, src_open)
    candidates = []
    for offset in product(*offsets):
        measured = {tuple(np.subtract(k, offset)): p for k, p in board.dots.items()}
        if all(k in measured for k in path):
            overlap = len(src.dots.keys() & measured.keys())
            score = (np.linalg.norm(offset - expected), -overlap, np.linalg.norm(offset))
            candidates.append((score, replace(board, dots=measured)))
    return sorted(candidates, key=lambda pair: pair[0])


def live_board(obs, src, path, ctx):
    """Match full grid extents before interpreting relative row/column IDs."""
    views = [obs]
    board = best = None
    for attempt in range(3):
        try:
            board = Board.observe(views[-1], np.angle(src.step), views[:-1])
            candidates = match_grid(src, board, path)
            # Preserve the strongest fully measured alternative if a later
            # noisy view cannot produce any complete registration.
            if candidates:
                best = candidates[0][1]
            if len(candidates) == 1:
                return best
        except NeedObservation:
            pass
        if ctx is None or attempt == 2:
            break
        if attempt == 0 or board is None:
            ctx.hold(2)
        else:
            # Move the wrist to see behind a persistent occluder at a
            # clearance that also accommodates the measured field width.
            points = np.array(list(board.dots.values()))
            center = points.mean(0)
            center[2] = max(obs.tcp[2], center[2] + np.linalg.norm(np.ptp(points, axis=0)) * .7)
            ctx.move(center, obs.tcp[3:], max_ticks=70)
        views.append(ctx.current)
    if best is not None:
        return best
    raise NeedObservation('Cannot establish a common grid extent with all required dots')


def highlight_duration(frames, board, path):
    """Estimate visual persistence from completed flashes for return visits."""
    if len(set(path)) == len(path):
        return None
    seconds = np.array([o.ref.time_s for o in frames])
    if seconds[-1] <= seconds[0]:
        seconds = np.arange(len(frames)) * frames[0].control_dt
    spans = []
    for key in dict.fromkeys(path):
        patch = board.patch(key)
        start = None
        for time, frame in zip(seconds, frames):
            state = cap_state(frame, patch)
            if state is None:
                continue
            if active(state):
                if start is None:
                    start = time
            elif start is not None:
                spans.append(time - start)
                start = None
    return float(np.median(spans)) if spans else None


def measure_stick(frames, board, ctx=None):
    """Use one wrist frame when reliable, then temporal or side-view evidence."""
    obs = frames[0]
    try:
        return Stick.observe(obs, board)
    except NeedObservation:
        pass
    if ctx is not None:
        # A static hold costs fewer steps than leaving the reset vantage.
        extra = min(8, ctx.summary()['steps_left'] // 10)
        if extra > 0:
            ctx.hold(extra)
            frames = ctx.exec_frames[-(extra + 1):]
    if len(frames) > 1:
        try:
            return Stick.wrist_series(frames[:9], board)
        except NeedObservation:
            pass
    if ctx is None:
        return Stick.side_view(frames[::max(1, len(frames) // 12)], board)
    # Raise a low tool to clear the support segmentation plane. A short
    # shaft outside the wrist field of view needs front views instead.
    center = np.mean(list(board.dots.values()), axis=0)
    if ctx.current.tcp[2] - center[2] < .2:
        ctx.move(center + [0, 0, .3], obs.tcp[3:], max_ticks=65)
        try:
            return Stick.observe(ctx.current, board)
        except NeedObservation:
            pass
    else:
        ctx.move(center + [0, 0, .11], obs.tcp[3:], max_ticks=85)
    return Stick.side_view(ctx.exec_frames[-10:], board)


@dataclass
class Drawing:
    board: Board
    stick: Stick
    path: list
    orientation: Rotation
    gap: float
    persistence: float | None = None

    @classmethod
    def transfer(cls, frames, obs, ctx=None):
        # Fuse observations before setting the demo grid origin. In
        # particular an edge row may be hidden in the first frame.
        views = [frames[i] for i in np.linspace(0, len(frames) - 1, 6, dtype=int)[1:]]
        src = Board.observe(frames[0], extra=views)
        tool = measure_stick(frames, src)
        path, gap = decode(frames, src, tool)
        board = live_board(obs, src, path, ctx)
        stick = measure_stick([ctx.current if ctx is not None else obs], board, ctx)
        # Drawing orientation has a free yaw. Rotate just enough to align
        # the actual shaft, independently of the in-plane board transform.
        return cls(board, stick, path, stick.upright(frames[-1].tcp), gap,
                   highlight_duration(frames, src, path))

    def target(self, key):
        return self.board.dots[key] + [0, 0, self.gap]
