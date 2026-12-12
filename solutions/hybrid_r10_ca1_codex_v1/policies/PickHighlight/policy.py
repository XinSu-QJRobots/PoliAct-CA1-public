"""Remember discs before rearrangement, then lift the indicated cubes."""
import re
import numpy as np

from poliact.runtime import EpisodeContext
from poliact.perception.geometry import top_down
from poliact.control import press_contact, inspect_workspace
from poliact.contracts import EpisodeEnded, NeedObservation, SkillStatus
from .vision import Table, highlights, cloud, square_angle
from .memory import Memory, MIN_TOP_QUALITY
from .clearance import stance, margin, free_support, nearby_support

ACTION_SPACE = 'joint_servo'


def steps_left(ctx):
    o = ctx.current
    return o.max_steps - o.ref.step


def stated_count(goal):
    """Optional cue-completeness check. The ordinary instruction says 'all'."""
    numbers = 'zero one two three four five six seven eight nine ten eleven twelve'.split()
    match = re.search(r'\b(\d+|' + '|'.join(numbers) + r')\s+(?:highlighted|marked|lit)\s+(?:cube|block|object)s?\b', goal.lower())
    if match:
        token = match.group(1)
        return int(token) if token.isdigit() else numbers.index(token)
    return None


def resolve_cues(tracks, expected, tcp=None):
    """Select marked identities using coverage, persistence and the instruction."""
    peak = max((t.cue for t in tracks), default=0.)
    if expected is None and peak == 0:
        # With no cue evidence at all, use the minimum implied count and
        # the observed visibility and reach cost. Partial rings retain
        # their relative ranking below regardless of their absolute area.
        expected = 1
    if expected is not None:
        # Treat the stated count as a constraint on the whole population.
        # Prefer measured rings, then cubes whose surroundings were hidden
        # while cues were visible. Only a fresh, clear pose can be picked.
        def rank(t):
            distance = np.linalg.norm(t.cube.xy - tcp[:2]) if tcp is not None else 0.
            return (t.cue, t.cue_total, t.hidden_during_cues, t.seen, t.cube.quality, -distance)
        selected = sorted(tracks, key=rank, reverse=True)[:expected]
        for t in tracks:
            t.target = t in selected
    elif tracks:
        # A partial view reduces possible coverage. Normalize the evidence
        # to the best supported cue as well as the expected full annulus.
        threshold = min(.34, .5*max(t.cue for t in tracks))
        for t in tracks:
            t.target = t.cue > 0 and t.cue >= threshold


def watch(ctx, memory):
    """Admit newly revealed cubes and score rings at current measurements."""
    start = ctx.current.ref.time_s
    last = None
    expected = stated_count(ctx.current.goal)
    table = memory.table
    # Reserve the majority of the horizon for pressing and manipulation.
    # With no motion evidence, use the full observation allowance even for
    # intermittent cues. Keep discovery active until that transition.
    allowance = .2 * steps_left(ctx) * ctx.current.control_dt
    origins = {}
    while steps_left(ctx) > 150 and ctx.current.ref.time_s - start < allowance:
        obs = ctx.current
        if table.button is None:
            table.button = table.find_button(obs)
            if table.button is not None:
                memory.tracks = [t for t in memory.tracks if np.linalg.norm(t.cube.xy - table.button[:2]) > t.side]
        visible = [t for t in memory.tracks if t.seen and not t.ambiguous]
        scores = highlights(table, obs, [t.cube for t in visible])
        for t, score in zip(visible, scores):
            t.cue = max(t.cue, float(score))
            t.cue_total += float(score)*obs.control_dt
            if score > .34:
                t.target = True
                last = obs.ref.time_s
        if last == obs.ref.time_s:
            origins = {t: t.cube.xy for t in visible}
            for t in memory.tracks:
                exposure = t.cube.quality if t in origins else 0.
                t.hidden_during_cues += (1. - exposure)*obs.control_dt
        if last is not None and obs.ref.time_s > last:
            complete = expected is None or len(memory.remaining()) == expected
            # The cue precedes the rearrangement. Detect coordinated displacement,
            # not a single twitch or an assumed duration between flashes.
            moved = sum(t in origins and np.linalg.norm(t.cube.xy - origins[t]) > .65*t.side
                        for t in visible)
            if complete and (moved >= 2 or expected is not None):
                break
        ctx.hold(1, gripper=1)
    memory.discover = False
    resolve_cues(memory.tracks, expected, ctx.current.tcp)


def press(ctx, table, role):
    # Confirm the fixed cap before each approach. Only repeat observation,
    # never repeat an uncertain physical press.
    for attempt in range(2):
        cap = table.find_button(ctx.current, table.button)
        if cap is not None:
            table.button = cap
            result = press_contact(ctx, cap, role=role, retreat_m=.09, contact_hold_ticks=3,
                                   descent_step_m=.003, max_ticks=130)
            if result.status == SkillStatus.VERIFIED:
                return
            if result.steps_used or result.status != SkillStatus.NEEDS_OBSERVATION:
                raise NeedObservation(result.reason)
        if attempt == 0:
            inspect_workspace(ctx, settle_ticks=2, step_reserve=55)
    raise NeedObservation('Button hidden')


def verified_top(obs, xy, yaw, top, side):
    # At closing height the far edge is truncated in the wrist camera. Check
    # the visible strip across the jaws instead of fitting a new centre to it.
    p = cloud(obs.cameras['wrist'])
    pts = p[np.abs(p[..., 2] - top) < .11*side, :2] - xy
    u = pts @ [np.cos(yaw), np.sin(yaw)]
    v = pts @ [-np.sin(yaw), np.cos(yaw)]
    strip = v[(np.abs(u) < .46*side) & (np.abs(v) < .68*side)]
    if np.count_nonzero(np.abs(strip) < .25*side) < 20:
        return False
    # Trim outer pixels from the jaw backs when the hand is closed.
    edges = np.percentile(strip, [10, 90]) / side
    return bool(np.max(abs(edges - [-.4, .4])) < .15)


def lower(ctx, memory, t, xy, yaw, z):
    """Observe on every descent tick. Reject crossing paths before contact."""
    rpy = top_down(yaw)
    site = xy
    high = z + .128
    goal = z + .005
    # Reserve a final approach and press. Every retry consumes fresh steps
    # and reopens the search for a measured alternative if the path closes.
    retry = False
    while steps_left(ctx) > 85:
        if retry:
            ctx.move(np.r_[ctx.current.tcp[:2], high], rpy, gripper=-1, max_ticks=32)
            ctx.hold(4, gripper=-1)
        retry = True
        horizon = (high-goal)/.09 + 7*ctx.current.control_dt
        # A projected crossing often clears as a neighbor turns.
        until = ctx.current.ref.time_s + 2.5
        while (margin(site, yaw, t, memory, horizon) <= .002
               and ctx.current.ref.time_s < until and steps_left(ctx) > 160):
            ctx.hold(2, gripper=-1)
        if (margin(site, yaw, t, memory, horizon) <= .002 or
                not free_support(ctx.current, site, memory, t, yaw)):
            alternate = nearby_support(ctx.current, xy, memory, t, yaw, horizon)
            if alternate is None:
                ctx.hold(4, gripper=-1)
                continue
            site = alternate
            ctx.move(np.r_[site, high], rpy, gripper=-1, max_step_m=.012, max_ticks=55)
        for _ in range(45):
            obs = ctx.current
            dz = obs.tcp[2] - goal
            # Account for servo lag and opening time. A veto never generates
            # a contact command from an extrapolated position.
            horizon = max(0., dz)/.09 + 7*obs.control_dt
            if margin(site, yaw, t, memory, horizon) <= .002:
                break
            if obs.tcp[2] - z > max(memory.table.heights) + .015:
                if not free_support(obs, site, memory, t, yaw):
                    break
            if dz < .004:
                return site
            ctx.act(np.r_[site, max(goal, obs.tcp[2] - .013), rpy, -1])
    raise NeedObservation('Return site obstructed')


def pick(ctx, memory, t, yaw):
    h = t.side
    top = memory.table.base + h
    above = top + .081
    rpy = top_down(yaw)
    initial = t.cube.xy
    ctx.move(np.r_[initial, above], rpy, gripper=1, max_ticks=90)
    if not t.ready() or np.linalg.norm(t.cube.xy - initial) > .3*h:
        return 'moved'
    xy = t.cube.xy
    yaw += square_angle(t.cube.yaw - yaw)
    rpy = top_down(yaw)
    if margin(xy, yaw, t, memory) <= .002:
        return 'obstructed'
    ctx.move(np.r_[xy, top + .015], rpy, gripper=1, max_step_m=.015,
             tolerance_m=.003, max_ticks=28)
    if (not t.ready() or np.linalg.norm(t.cube.xy - xy) > .14*h or
            margin(t.cube.xy, yaw, t, memory) <= .002):
        ctx.move(np.r_[ctx.current.tcp[:2], above], rpy, gripper=1, max_ticks=32)
        return 'unstable'
    xy = t.cube.xy
    z = memory.table.base + .55*h
    ctx.move(np.r_[xy, z], rpy, gripper=1, max_step_m=.01, tolerance_m=.003, max_ticks=20)
    obs = ctx.current
    if (not t.seen or t.ambiguous or np.linalg.norm(t.cube.xy - xy) > .36*h or
            not verified_top(obs, xy, yaw, top, h) or margin(xy, yaw, t, memory) <= .002):
        ctx.move(np.r_[obs.tcp[:2], above], rpy, gripper=1, max_ticks=30)
        return 'unconfirmed'
    memory.carried = t
    ctx.hold(7, gripper=-1)
    if .54*h < ctx.current.fingers_m.sum() < 1.32*h:
        ctx.move(np.r_[xy, z + .128], rpy, gripper=-1, max_step_m=.014, max_ticks=36)
        lifted = ctx.hold(4, gripper=-1)
        rise = lifted.tcp[2] - obs.tcp[2]
        t.done = bool(rise > .095 and .54*h < lifted.fingers_m.sum() < 1.32*h and
                      verified_top(lifted, lifted.tcp[:2], yaw, top + rise, h))
        if lifted.fingers_m.sum() > .54*h:
            xy = lower(ctx, memory, t, xy, yaw, z)
            if t.done and ctx.current.fingers_m.sum() > .54*h:
                memory.release(xy, ctx.current)
    if memory.releasing is None:
        memory.carried = None
    ctx.hold(7, gripper=1)
    ctx.move(np.r_[xy, above], rpy, gripper=1, max_step_m=.018, max_ticks=32)
    return 'lifted' if t.done else 'miss'


def choose(memory, tcp):
    feasible = []
    for t in memory.remaining():
        if not t.ready():
            continue
        pose = stance(t, memory, tcp)
        if pose is not None:
            cost, yaw = pose
            score = cost + np.linalg.norm(t.cube.xy - tcp[:2]) + .3*t.attempts
            feasible.append((score, t, yaw))
    return min(feasible, key=lambda option: option[0]) if feasible else None


def execute(ctx, events):
    for _ in range(10):
        table = Table(ctx)
        if table.base is not None:
            break
        ctx.hold(1, gripper=1)
    else:
        raise NeedObservation('Support not visible')
    memory = Memory(table, ctx.current)
    ctx.register_observer(memory.ingest)
    watch(ctx, memory)
    events.append(['cues', ctx.current.ref.step, [round(t.cue, 2) for t in memory.tracks]])
    if not memory.remaining():
        raise NeedObservation('No reliable highlights')
    press(ctx, table, 'start')
    events.append(['start', ctx.current.ref.step])
    waited = 0
    # Bound reapproaches by remaining control time. Moving away from an
    # approach cannot exhaust a fixed quota of attempts before contact.
    while memory.remaining() and steps_left(ctx) > 150:
        obs = ctx.current
        option = choose(memory, obs.tcp)
        if option is None:
            if waited >= 20:
                # Before giving up on a crowded scene, clear both views and
                # retry selection from a fresh stationary interval.
                inspect_workspace(ctx, settle_ticks=6, step_reserve=150)
                obs = ctx.current
                option = choose(memory, obs.tcp)
                if option is None or steps_left(ctx) <= 150:
                    break
            else:
                if waited in (1, 10) and any(not t.seen or t.ambiguous or t.cube.quality <= MIN_TOP_QUALITY
                                             for t in memory.remaining()):
                    inspect_workspace(ctx, settle_ticks=2, step_reserve=150)
                else:
                    ctx.hold(6, gripper=1)
                waited += 1
                continue
        waited = 0
        _, target, yaw = option
        target.attempts += 1
        events.append(['aim', obs.ref.step, memory.tracks.index(target), target.cube.xy.round(3).tolist(), round(float(yaw), 2)])
        status = pick(ctx, memory, target, yaw)
        if ctx.current.ref.step == obs.ref.step:
            ctx.hold(2, gripper=1)
        events.append([status, ctx.current.ref.step])
    if memory.remaining():
        raise NeedObservation('Remaining targets lack safe confirmed grasps or time')
    if steps_left(ctx) > 20:
        press(ctx, table, 'finish')
        events.append(['finish', ctx.current.ref.step])


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()
    events = []
    try:
        execute(ctx, events)
    except (EpisodeEnded, NeedObservation) as end:
        events.append([str(end), ctx.current.ref.step])
    return {'summary': ctx.summary(), 'events': events}
