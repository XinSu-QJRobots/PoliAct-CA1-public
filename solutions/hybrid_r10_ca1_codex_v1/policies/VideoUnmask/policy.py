"""In-place reveal memory and measured vertical lift/return."""
import numpy as np
from poliact.contracts import EpisodeEnded, NeedObservation
from poliact.perception.geometry import top_down
from poliact.runtime import EpisodeContext

from .clearance import Scene
from .instruction import parse, schedule
from .memory import recall
from .vision import survey, resolve, visible_top

ACTION_SPACE = 'joint_servo'
OPEN, CLOSE = 1, -1


class Unavailable(NeedObservation):
    """The attempt ended without lifting. The hand is clear for another approach."""


class EmptyGrasp(Unavailable):
    """An empty closure was released and the arm has withdrawn."""


def move(ctx, xy, z, yaw, grip=OPEN, step=.035, tolerance=.004, ticks=70):
    target = np.r_[xy, z]
    ctx.move(target, top_down(yaw), gripper=grip, max_step_m=step,
             tolerance_m=tolerance, rotation_tolerance_rad=.04, max_ticks=ticks)
    if np.linalg.norm(ctx.current.tcp[:3] - target) > tolerance + .001:
        raise NeedObservation('motion fell short')


def travel(ctx, scene, xy, z, yaw):
    # Validate the whole corridor before moving. Only a geometric rejection
    # can select an alternative. Errors from actual commands propagate.
    try:
        route = list(scene.route(ctx.current.tcp.copy(), xy, z, yaw))
    except NeedObservation as error:
        raise Unavailable(str(error)) from error
    for waypoint in route:
        move(ctx, *waypoint)


def contact_z(face, site):
    # Allow for fingertips extending below TCP, independently of cover height.
    depth = min(.010, .24 * face.width)
    if site.shoulder is not None:
        depth = min(depth, face.z - site.shoulder - .0115)
    if depth < .002:
        raise Unavailable('insufficient clearance above shoulder')
    return face.z - depth


def heading(scene, face, site):
    # Either axis of the square may be used as the closing direction.
    z = contact_z(face, site)
    other = face.yaw - np.copysign(np.pi/2, face.yaw)
    for yaw in (face.yaw, other):
        if scene.column_clear(face.xy, z, yaw, face):
            return yaw
    raise Unavailable('obstructed grasp')


def reachable_sites(scene, sites):
    feasible = []
    for site in sites:
        try:
            heading(scene, site, site)
            feasible.append(True)
        except Unavailable:
            feasible.append(False)
    return feasible


def prepare(ctx, scene, site):
    face = resolve(ctx.current, site, scene.opening)
    if face is None:
        # Use the initial measured address only to position the camera above
        # the work. Obtain a new, unique square before any contact approach.
        height = max(site.z + .13, scene.transit_height(ctx.current.tcp[:2], site.xy))
        travel(ctx, scene, site.xy, height, site.yaw)
        face = resolve(ctx.current, site, scene.opening)
    if face is None:
        home = scene.home
        travel(ctx, scene, home[:2], home[2], home[5])
        face = resolve(ctx.current, site, scene.opening)
    if face is None:
        raise Unavailable('cover missing or moved')
    yaw = heading(scene, face, site)
    # Refit at short range. If cropped, widen the view once before giving up.
    for clearance in (.065, .13):
        travel(ctx, scene, face.xy, face.z + clearance, yaw)
        near = resolve(ctx.current, face, scene.opening)
        if near is not None:
            break
    if near is None:
        raise Unavailable('square not resolved at approach')
    yaw = near.yaw + np.round((yaw - near.yaw) / (np.pi/2)) * np.pi/2
    contact = contact_z(near, site)
    if not scene.column_clear(near.xy, contact, yaw, near):
        raise Unavailable('insufficient hand clearance')
    return near, contact, yaw


def confirm_top(ctx, face, z, grip):
    for attempt in range(3):
        if attempt:
            ctx.hold(1, grip)
        if visible_top(ctx.current, face.xy, z, face.width):
            return True
    return False


def sustained(samples, gap):
    """Check uninterrupted finger separation under the close command."""
    return len(samples) > 1 and all(abs(sum(o.fingers_m)-gap) < .2*gap for o in samples)


def lift(ctx, scene, site):
    near, contact, yaw = prepare(ctx, scene, site)
    above = ctx.current
    move(ctx, near.xy, contact, yaw, step=.014, tolerance=.0018, ticks=40)
    if not confirm_top(ctx, near, near.z, OPEN):
        move(ctx, near.xy, near.z + .065, yaw, ticks=20)
        raise Unavailable('missing surface between open jaws')
    ctx.hold(8, CLOSE)
    gap = sum(ctx.current.fingers_m)
    if not .6 * near.width < gap < min(scene.opening-.001, 1.24 * near.width):
        # No ascent has occurred. Open in place first, then withdraw vertically
        # and let the scheduler try another legal site or a fresh measurement.
        ctx.hold(8, OPEN)
        if sum(ctx.current.fingers_m) < .9 * scene.opening:
            raise NeedObservation('could not release a missed grasp')
        move(ctx, near.xy, near.z + .065, yaw, ticks=20)
        raise EmptyGrasp('grasp aperture inconsistent with boss')
    closed = ctx.current
    start = len(getattr(ctx, 'exec_frames', ())) - 1
    move(ctx, near.xy, contact + .132, yaw, CLOSE, step=.017, ticks=35)
    ctx.hold(2, CLOSE)
    rise = ctx.current.tcp[2] - closed.tcp[2]
    seen = confirm_top(ctx, near, near.z + rise, CLOSE)
    top = ctx.current
    held_at_top = sum(top.fingers_m) > .6 * near.width
    # A narrow wrist view can be blocked by closed fingers throughout a lift.
    # In that case require the boss-sized gap to persist through both legs.
    move(ctx, near.xy, contact + .006, yaw, CLOSE, step=.017, tolerance=.0025, ticks=35)
    samples = ctx.exec_frames[start:] if start >= 0 else (closed, top, ctx.current)
    verified = rise > .11 and held_at_top and (seen or sustained(samples, gap))
    ctx.hold(8, OPEN)
    if sum(ctx.current.fingers_m) < max(.9 * scene.opening, (gap+scene.opening)/2):
        raise NeedObservation('release obstructed')
    move(ctx, near.xy, near.z + .065, yaw, ticks=20)
    if not verified:
        raise NeedObservation('could not verify lifted cover')
    return above


def extend_survey(ctx, scene, plane, sites, views, seek=False):
    """Add both cover geometry and obstacles from unloaded views."""
    support = float(plane['center'][2])
    expanded = sites
    for ob in views:
        scene.observe(ob)
        expanded = survey(ob, support, scene.opening, expanded)
    if seek and len(expanded) == len(sites) and ctx.current.steps_left > 90:
        # Change the viewing angle toward the observed table centre. Keep the
        # hand high enough for the whole transit corridor, including pillars.
        xy = np.asarray(plane['center'])[:2]
        z = max(scene.home[2] - scene.opening, scene.transit_height(ctx.current.tcp[:2], xy))
        try:
            travel(ctx, scene, xy, z, scene.home[5])
        except Unavailable:
            return expanded
        scene.observe(ctx.current)
        expanded = survey(ctx.current, support, scene.opening, expanded)
    return expanded


def execute(ctx):
    # Calibrate aperture at the high vantage even after a partly closed reset.
    if sum(ctx.current.fingers_m) < .079 and ctx.current.steps_left > 6:
        ctx.hold(6, OPEN)
    initial = ctx.current
    requests = parse(initial.goal)
    plane = ctx.perception.estimate_support(initial)
    if plane is None or not requests:
        raise NeedObservation('unresolved support or instruction')
    support = float(plane['center'][2])
    scene = Scene(initial, support)
    sites = survey(initial, support, scene.opening)
    scores = recall(ctx.demo_frames, sites, support)
    feasible = reachable_sites(scene, sites)
    sequence = schedule(initial, requests, sites, scores, reachable=feasible)
    uncertain = sequence is None
    if uncertain:
        if ctx.current.steps_left > 90:
            home = scene.home
            try:
                travel(ctx, scene, home[:2], home[2]-1.5*scene.opening, home[5])
            except Unavailable:
                ctx.log('survey', reason='second vantage obstructed')
            else:
                sites = extend_survey(ctx, scene, plane, sites, [ctx.current])
                scores = recall(ctx.demo_frames, sites, support)
                feasible = reachable_sites(scene, sites)
        sequence = schedule(initial, requests, sites, scores, reachable=feasible, final=True)
    if not sequence:
        raise NeedObservation('insufficient evidence for requested sequence')
    ctx.log('memory', sites=[sites[k].xy.tolist() for _,k in sequence if k is not None])
    # Commit the instruction and site together. No execution sightings of
    # revealed cubes are written back into the video evidence.
    completed, views = [], []
    attempted, empty, retried = set(), set(), set()
    surveyed_at = -1
    while sequence or views:
        if ctx.current.steps_left < 35:
            raise NeedObservation('insufficient steps for a new lift')
        missing = bool(sequence) and sequence[0][1] is None
        if missing or views:
            # Reconsider every provisional assignment when the previous lift
            # gives a new sightline, even if the old plan filled every slot.
            if missing and surveyed_at == len(completed):
                raise NeedObservation('required site still missing')
            if missing:
                surveyed_at = len(completed)
            expanded = extend_survey(ctx, scene, plane, sites, views, seek=missing)
            views.clear()
            if len(expanded) > len(sites) or any(a is not b for a,b in zip(expanded, sites)):
                sites = expanded
                scores = recall(ctx.demo_frames, sites, support)
            feasible = [ok and (j not in attempted or j in empty)
                        for j,ok in enumerate(reachable_sites(scene, sites))]
            sequence = schedule(initial, requests, sites, scores, reachable=feasible,
                                final=True, completed=completed, deferred=attempted,
                                exhausted=surveyed_at == len(completed))
            continue
        group, k = sequence.pop(0)
        if k in attempted:
            # An empty closure permits one new grasp only after a fresh fit.
            if k not in empty or k in retried or resolve(ctx.current, sites[k], scene.opening) is None:
                raise NeedObservation('no safe new lift available')
            retried.add(k)
        attempted.add(k)
        try:
            with ctx.control_deadline(min(ctx.current.max_steps, ctx.current.ref.step + 270)):
                above = lift(ctx, scene, sites[k])
        except Unavailable as error:
            uncertain = True
            if isinstance(error, EmptyGrasp) and k not in retried:
                empty.add(k)
            else:
                empty.discard(k)
                feasible[k] = False
            sequence = schedule(initial, requests, sites, scores, reachable=feasible,
                                final=True, completed=completed, deferred=attempted,
                                exhausted=surveyed_at == len(completed))
            if not sequence:
                raise
        else:
            if uncertain or requests[group].count is None:
                views.extend((above, ctx.current))
            completed.append((group, k))
            empty.clear()
            # A transit veto is specific to its origin. After a confirmed lift
            # and return, untouched sites have a new approach from this pose.
            # Between completions each site can be tried only once.
            attempted.clear()
            feasible = reachable_sites(scene, sites)


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()
    try:
        execute(ctx)
    except EpisodeEnded:
        pass
    except NeedObservation as error:
        ctx.log('stopped', reason=str(error))
        return {'summary': ctx.summary(), 'stopped': str(error)}
    return {'summary': ctx.summary()}
