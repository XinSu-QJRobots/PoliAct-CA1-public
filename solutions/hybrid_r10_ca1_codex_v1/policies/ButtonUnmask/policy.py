"""Press once, watch the reveal, then service the locked requests in order."""
import numpy as np
from poliact.runtime import EpisodeContext
from poliact.contracts import EpisodeEnded, NeedObservation
from poliact.perception.geometry import top_down
from poliact.control import press_contact
from .vision import Table
from .reveal import Reveal

ACTION_SPACE = 'joint_servo'
LAST_PRESS = 89
OPEN, CLOSED = 1, -1


def transit(ctx, table, goal, yaw, gripper):
    """Check the whole sweep before moving. Clear all crossing posts together."""
    start = ctx.current.tcp[:3]
    delta = goal[:2] - start[:2]
    peak = None
    for centre, radius, top in table.posts:
        u = np.clip((centre - start[:2]) @ delta / max(1.e-9, delta @ delta), 0., 1.)
        distance = np.linalg.norm(start[:2] + u*delta - centre)
        if distance > radius + .105:
            continue
        for p in (start, goal):
            if p[2] <= top and np.linalg.norm(p[:2] - centre) <= radius:
                raise NeedObservation('Site intersects an obstacle')
        peak = top if peak is None else max(top, peak)
    if peak is None or min(start[2], goal[2]) > peak + .035:
        return
    # Keep the sweep above the highest intersecting post. Separate vertical
    # motion lets us enter or leave a high pose directly over a post.
    clearance = peak + .045
    if start[2] < clearance:
        ctx.move(np.r_[start[:2], clearance], ctx.current.tcp[3:], gripper=gripper, max_step_m=.04, max_ticks=60)
    if goal[2] < clearance:
        ctx.move(np.r_[goal[:2], clearance], top_down(yaw), gripper=gripper, max_step_m=.04, max_ticks=75)


def locate(ctx):
    # A transient hole can break the outline of the button. Use a short
    # recheck and a shifted wrist view while retaining ample press time.
    for trial in range(4):
        try:
            return Table(ctx, ctx.current)
        except NeedObservation:
            if trial == 3:
                raise
            if trial == 1:
                tcp = ctx.current.tcp
                lateral = ctx.current.cameras['wrist'].camera_to_world[:3, 0].copy()
                lateral[2] = 0.
                ctx.move(tcp[:3] + .04*lateral, tcp[3:], gripper=OPEN, max_step_m=.04, max_ticks=8)
            else:
                ctx.hold(1, gripper=OPEN)


def watch(ctx, table):
    memory = Reveal(table, ctx.current.goal)
    if not memory.order:
        raise NeedObservation('No requested color')
    dt = ctx.current.control_dt
    # Record both views throughout contact, including any pre-press flashes.
    stride = max(1, round(.15 / dt))  # only the interval between plan checks
    for frame in ctx.exec_frames:
        memory.observe(frame)
    detach = ctx.register_observer(memory.observe)
    try:
        with ctx.control_deadline(LAST_PRESS):
            transit(ctx, table, table.button, 0., CLOSED)
        # The contact primitive bounds and latches the press. A comparison
        # of two noisy z measurements cannot establish native registration.
        press_contact(ctx, table.button, deadline_step=LAST_PRESS,
                      hover_m=.025, overtravel_m=.014, step_m=.04,
                      descent_step_m=.005, contact_hold_ticks=3, retreat_m=.09)
        transit(ctx, table, table.home, table.home[5], OPEN)
        ctx.move(table.home[:3], table.home[3:], gripper=OPEN, max_ticks=75, max_step_m=.04)
        # Wait for coverage and a quiet period. Reserve motion time per lift.
        cap = ctx.current.ref.step + round(12 / dt)
        inspected = []
        while ctx.current.ref.step < cap:
            quiet = ctx.current.ref.time_s - memory.last_change
            plan = memory.plan() if quiet > .7 else []
            lifts = sum(len(xs) for _, xs in plan) or sum(n or 1 for _, n in memory.order)
            spare = ctx.current.steps_left - 90 * lifts
            if spare <= stride:
                break
            if quiet > .7:
                pending = memory.unconfirmed(inspected, missing=not plan and quiet > 2)
                if plan and pending is None and (quiet > 2 or all(n for _, n in memory.order)):
                    break
                if quiet > 2 and pending is not None and spare > 75:
                    # Inspect unmatched sightings once per spatial site. A
                    # close view at one end can hide the other end of the table.
                    inspected.append(pending)
                    view = np.r_[pending.xy, table.floor + .22]
                    try:
                        transit(ctx, table, view, 0., OPEN)
                        ctx.move(view, top_down(), gripper=OPEN, max_step_m=.035, max_ticks=65)
                    except NeedObservation as exc:
                        ctx.log('inspection', reason=str(exc))
                    continue
                if quiet > 2 and plan:
                    break
            ctx.hold(stride, gripper=OPEN)
        # Lock every supported site, including same-color alternatives for a
        # failed approach. The execution phase consumes each site at most once.
        pool = {color: [] for color in memory.wanted}
        assigned = set()
        for color, xy, _ in memory.bindings(final=True):
            site = min(memory.covered, key=lambda f: np.linalg.norm(f.xy - xy))
            if site not in assigned and color in pool:
                pool[color].append(site)
            assigned.add(site)
        reserve = sorted((f for f in memory.covered if f not in assigned),
                         key=lambda f: (f.quality, memory.weight[f]), reverse=True)
        return memory.order, pool, reserve
    finally:
        detach()


def approach(ctx, table, face, height):
    # At most a quarter turn separates equivalent grips. Prefer a neutral
    # wrist and, near a post, keep the palm's long axis clear of it.
    nearby = [(centre - face.xy, radius) for centre, radius, _ in table.posts
              if np.linalg.norm(centre - face.xy) < radius + .105]
    def clearance(angle):
        axis = np.array([np.cos(angle), np.sin(angle)])
        gap = min([.045] + [abs(delta @ axis) - radius for delta, radius in nearby])
        return gap - .008 * abs(angle)
    yaw = max((face.yaw + k*np.pi/2 for k in (-1, 0, 1)), key=clearance)
    transit(ctx, table, np.r_[face.xy, height], yaw, OPEN)
    ctx.move(np.r_[face.xy, height], top_down(yaw), gripper=OPEN, max_step_m=.033, max_ticks=75)
    return yaw


def handle(ctx, table, site):
    # If holes persist, change magnification, then check both cameras. Each
    # return value must come from the current RGB-D frame at this same site.
    for attempt in range(4):
        if attempt == 2:
            closer = np.r_[site.xy, site.z + .055]
            ctx.move(closer, ctx.current.tcp[3:], gripper=OPEN, max_step_m=.015, max_ticks=16)
        elif attempt:
            ctx.hold(1, gripper=OPEN)
        faces = table.read(ctx.current, watch=False, wrist_only=attempt < 2)[1]
        measured = []
        for face in faces:
            offset = np.linalg.norm(face.xy - site.xy) / site.width
            if offset > .5 or abs(face.z - site.z) > .5*site.width:
                continue
            # Prefer a complete, centred patch. On the final view a partial
            # square corroborated by the locked pose is still usable.
            if face.quality >= .6 or (attempt == 3 and offset < .18):
                measured.append((face.quality - offset, face))
        if measured:
            score, face = max(measured, key=lambda p: p[0])
            if score >= .63 or attempt == 3:
                return face
    raise NeedObservation('No clear handle after close inspection')


def lift(ctx, table, site):
    # Aim the open wrist at the measured location. Even when the arm blocks
    # both views after a release, this is sufficient for a non-contact hover.
    face = table.near(table.read(ctx.current, watch=False)[1], site.xy)
    aim = face if face is not None and face.quality >= .6 else site
    hover = max(aim.z, site.z) + .086
    for attempt in range(2):
        # Before a confirmed grasp, recover locally while the hand is empty.
        # Use a higher starting view on a retry for a fresh outline.
        try:
            yaw = approach(ctx, table, aim, hover + attempt * .04)
            face = handle(ctx, table, site)
            yaw += (face.yaw - yaw + np.pi/4) % (np.pi/2) - np.pi/4
            rpy = top_down(yaw)
            grip = np.r_[face.xy, face.z - .22 * face.width]
            ctx.move(grip, rpy, gripper=OPEN, max_step_m=.02, tolerance_m=.002, max_ticks=30)
        except NeedObservation as exc:
            ctx.log('pregrasp', reason=str(exc))
            tcp = ctx.current.tcp
            if tcp[2] < hover - .01:
                ctx.move(np.r_[tcp[:2], hover], tcp[3:], gripper=OPEN, max_ticks=25)
            if attempt or ctx.current.steps_left < 50:
                return False
            aim = site
            continue
        ctx.hold(7, gripper=CLOSED)
        width = ctx.current.fingers_m.sum()
        if .55 * face.width <= width <= 1.3 * face.width:
            break
        # Release even an edge pinch before re-observing. No lift has begun.
        ctx.hold(7, gripper=OPEN)
        ctx.move(np.r_[face.xy, hover], rpy, gripper=OPEN, max_ticks=25)
        if attempt or ctx.current.steps_left < 50:
            return False
        aim = face
    begin = len(ctx.exec_frames)
    lift_height = .116
    ctx.move(grip + [0, 0, lift_height], rpy, gripper=CLOSED, max_step_m=.019, max_ticks=30)
    ctx.hold(2, gripper=CLOSED)
    if ctx.current.fingers_m.sum() < .55 * face.width:
        # Distinguish slipping almost immediately from a possible completed
        # lift. Reopen above the table and verify return to the original site.
        held_rise = max((o.tcp[2] - grip[2] for o in ctx.exec_frames[begin:]
                         if o.fingers_m.sum() >= .55 * face.width), default=0.)
        ctx.hold(7, gripper=OPEN)
        if held_rise >= lift_height - .012:
            # The sustained grasp reached the commanded apex within servo
            # and closure tolerances. A subsequent slip leaves that progress.
            return True
        resting = table.near(table.read(ctx.current, watch=False)[1], site.xy)
        if resting is not None and abs(resting.z - face.z) < .2 * face.width:
            return None  # eligible for one fresh attempt after an early slip
        return False
    ctx.move(grip + [0, 0, .004], rpy, gripper=CLOSED, max_step_m=.019, tolerance_m=.003, max_ticks=30)
    ctx.hold(7, gripper=OPEN)
    ctx.move(np.r_[face.xy, hover], rpy, gripper=OPEN, max_step_m=.026, max_ticks=25)
    return True


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()
    events = []
    try:
        table = locate(ctx)
        order, pool, reserve = watch(ctx, table)
        for color, count in order:
            choices = pool[color]
            left = count if count is not None else max(1, len(choices))
            while (choices or reserve) and left:
                if not choices:
                    choices.append(reserve.pop(0))
                # With no surplus, visit the closest remaining member first.
                # Otherwise the strongest binding has priority.
                j = (np.argmin([np.linalg.norm(p.xy - ctx.current.tcp[:2]) for p in choices])
                     if len(choices) <= left else 0)
                site = choices.pop(j)
                events.append([color, site.xy.tolist(), ctx.current.ref.step])
                done = lift(ctx, table, site)
                if done is None and ctx.current.steps_left >= 50:
                    done = lift(ctx, table, site)
                if done:
                    left -= 1
            if left:
                raise NeedObservation('No more confirmed sites for ' + color)
    except NeedObservation as exc:
        events.append(str(exc))
    except EpisodeEnded:
        pass
    return {'summary': ctx.summary(), 'events': events}
