"""Imitate the interaction using live peg, hand and entry-face measurements."""
import numpy as np
from poliact.contracts import EpisodeEnded
from poliact.runtime import EpisodeContext
from .arm import Arm
from .scene import interpret, refine, basis, require, InsufficientEvidence
from .metrology import attached, aperture, check_pick, check_entry, section_view, refine_width, Slot

ACTION_SPACE = 'joint_angle'
DOWN = np.diag([1., -1., -1.])


def confirm(arm, measure, *args):
    """Reacquire missing depth while holding the current pose and jaw state."""
    for _ in range(2):
        try:
            return measure(arm.ctx.current, *args)
        except InsufficientEvidence:
            arm.settle(2)
    return measure(arm.ctx.current, *args)


def grasp_offset(task, center, nose):
    """Check the swept open hand before descending. Keep the indicated
    half when feasible and always keep the demonstrated insertion end."""
    length = task.peg.size[0]
    preferred = (.28 if task.grip_offset > 0 else task.grip_offset) * length
    box_axes = basis(task.box.axis)[:2, :2]
    palm_axes = basis(nose)[:2, :2]
    normals = np.hstack((box_axes, palm_axes))
    # Sweep the part of the open hand that reaches below the measured
    # roof. Front and wrist depth show slim pads, a wider palm starting
    # about 35 mm above TCP and a flared housing above 90 mm. Include
    # clearance for descent tracking and the uncertainty of both fits.
    roof = task.box.size[2] - max(.011, .56 * task.peg.size[2]) + .004
    half = [.014, .068] if roof < .035 else [.027, .105]
    if roof >= .09:
        half = [.035, .11]
    envelope = (abs(normals.T @ box_axes) @ (task.box.size[:2]/2)
                + abs(normals.T @ palm_axes) @ half)
    limit = .5 * length - .014  # leave pad support at the trailing end
    lower = max(-limit, min(.036, .6 * length) - length/2)
    require(lower <= limit and length - .014 > .02, 'too little pad support')
    preferred = np.clip(preferred, lower, limit)
    candidates = np.linspace(lower, limit, 41)
    # Prefer an extra tracking margin when it is available on the chosen
    # half. A narrow passage can still take the measured hand envelope.
    feasible = []
    for offset in [preferred, *candidates]:
        delta = center - offset * nose - task.box.center
        gap = np.max(abs(delta @ normals) - envelope)
        if gap > 0:
            feasible.append((offset * preferred < 0, -min(.008, gap), abs(offset - preferred), offset))
    require(feasible, 'no collision-free descent')
    return min(feasible)[-1]


def pickup(arm, task):
    peg = task.peg
    aim = basis(task.nose) @ DOWN
    xy = peg.center - .28 * peg.size[0] * task.nose
    height = task.floor + task.box.size[2] + max(.105, .75 * peg.size[0])
    hover = np.r_[xy, height]
    above = arm.oriented(hover, aim, task.pick_hint)
    arm.transit(above, task.floor + task.box.size[2] + .015)
    center, nose = confirm(arm, refine, task)
    aim = basis(nose) @ DOWN
    offset = grasp_offset(task, center, nose)
    xy = center - offset * nose
    grasp = np.r_[xy, task.floor + max(.011, .56 * peg.size[2])]
    pinched = arm.oriented(grasp, aim, task.pick_hint)
    lift = arm.line(grasp, np.r_[xy, height], aim, pinched)
    arm.transit(lift[-1], task.floor + task.box.size[2] + .015)
    sections = []
    arm.follow(lift[::-1], step=.008, settle=7,
               observe=lambda frame: sections.append(section_view(frame, task)))
    refine_width(sections, peg)
    require(np.linalg.norm(arm.ctx.current.tcp[:3] - grasp) < .003, 'missed pick position')
    confirm(arm, check_pick, task)
    arm.grip = -1
    arm.settle(11)
    task.reach = .5 * peg.size[0] + (center - arm.ctx.current.tcp[:2]) @ nose
    require(abs(arm.ctx.current.fingers_m.sum() - peg.size[1]) < .45*peg.size[1], 'jaw width inconsistent')
    arm.follow(lift, step=.008)


def measure_grip(arm, task):
    return confirm(arm, attached, task.peg, task.reach)


def consensus(views, peg, prior=None):
    # Do not aim using a truncated rectangle narrower than the peg beyond
    # the depth uncertainty. Pool partial passes before judging stability.
    usable = [v for v in views if np.all(v.size >= peg.size[1:] - .001)]
    if not usable:
        return None
    if len(usable) == 1:
        # A single complete recess can guide approach. Entry still requires
        # a new observation after alignment, including after any correction.
        view = usable[0]
        if prior is not None and np.any(view.size < peg.size[1:]):
            if np.linalg.norm(view.center - prior.center) > .0008 and np.prod(view.size) < np.prod(prior.size):
                return None
        return Slot(view.center, view.axes, view.size, 1)
    centers = np.array([v.center for v in usable])
    best = np.median(centers, axis=0)
    if np.median(np.linalg.norm(centers - best, axis=1)) > .001:
        return None
    axes = basis(np.median([v.axes[:, 0] for v in usable], axis=0))
    return Slot(best, axes, np.median([v.size for v in usable], axis=0), len(usable))


def observe_views(arm, path, task, pool=None, prior=None, **motion):
    views = [] if pool is None else pool

    def record(frame):
        try:
            views.append(aperture(frame, task))
        except InsufficientEvidence:
            pass

    arm.follow(path, observe=record, **motion)
    record(arm.ctx.current)
    return consensus(views, task.peg, prior)


def inspect_face(arm, task):
    # Look past the side of the held peg. Vary the viewing height to sample
    # different pixel/depth bins. Shift laterally if a jamb is hidden.
    h = task.box.size[2]
    aim = task.axes @ DOWN
    tip, orientation = measure_grip(arm, task)
    payload = (tip, orientation[0], task.peg.size)
    distance = tip[0] + .04
    height = h + max(.08, distance - .04)
    lateral = -.55 * min(h, task.span)
    views = []
    for shift in (0., -.3 * task.span, .3 * task.span):
        start = task.face + task.axes @ [-distance, lateral + shift, height]
        stop = start - np.array([0., 0., .055])
        try:
            q = arm.oriented(start, aim, task.insert_hint)
            scan = arm.line(start, stop, aim, q)
            transfer = arm.safe_path(q, task.floor + h + .008, payload)
        except InsufficientEvidence:
            continue
        arm.follow(transfer, step=.017)
        slot = observe_views(arm, scan, task, pool=views, step=.004)
        if slot is not None:
            return slot
        slot = observe_views(arm, scan[::-1], task, pool=views, step=.008)
        if slot is not None:
            return slot
        tip, orientation = measure_grip(arm, task)
        payload = (tip, orientation[0], task.peg.size)
    raise InsufficientEvidence('no consistent aperture across views')


def alignment(grip, slot):
    tip, orientation = grip
    aim = slot.axes @ orientation
    return slot.center - aim @ tip, aim


def stroke(arm, task, slot, grip, speed):
    # Densely sample the mouth just before entry, when its projected size is
    # largest. The earlier side view guards against a partly hidden opening.
    normal = slot.axes[:, 0]
    contact, aim = alignment(grip, slot)
    near = contact - .009 * normal
    q = arm.ik(near, aim, arm.command)
    close = observe_views(arm, [arm.command, q], task, prior=slot, speed=.015, step=.003, settle=5)
    require(np.linalg.norm(arm.ctx.current.tcp[:3] - near) < .001, 'misaligned approach')
    if close is not None:
        change = np.linalg.norm(close.center - slot.center)
        require(change < min(slot.size)/2, 'entry moved out of registration')
        slot = close
        normal = slot.axes[:, 0]
        contact, aim = alignment(grip, slot)
        near = contact - .009 * normal
        if change > .0007:
            q = arm.ik(near, aim, arm.command)
            arm.follow([arm.command, q], step=.001, settle=6)
            require(np.linalg.norm(arm.ctx.current.tcp[:3] - near) < .001, 'entry correction failed')
    # Cancel steady tracking error transverse to the insertion line. Bound
    # servo correction and axial lag so a stall doesn't build pushing force.
    confirm(arm, check_entry, slot)
    transverse = slot.axes[:, 1:]
    bias = np.zeros(2)
    # Continue until native termination or the measured jaw clearance is spent.
    overhang = (slot.center - contact) @ normal
    # Reserve the axial pad envelope seen in the wrist point cloud.
    travel = .009 + overhang - .014
    require(travel > .009, 'no axial clearance')
    for distance in np.linspace(0., travel, 1 + int(np.ceil(travel / speed))):
        error = near - arm.ctx.current.tcp[:3]
        if distance + error @ normal > .0035:
            return slot, aim
        bias = np.clip(bias + .18 * (error @ transverse), -.001, .001)
        target = near + distance * normal + transverse @ bias
        arm.tick(arm.ik(target, aim, arm.command))
    arm.settle(6)
    return slot, aim


def insert(arm, task, slot):
    contact, aim = alignment(measure_grip(arm, task), slot)
    stand = contact - .035 * slot.axes[:, 0]
    q = arm.ik(stand, aim, arm.command)
    arm.follow([arm.command, q], speed=.026, step=.005, settle=6)
    grip = measure_grip(arm, task)
    slot, aim = stroke(arm, task, slot, grip, .00085)
    # Native success ends the episode inside tick(). If the first stroke
    # binds or runs out of clearance, unload along the measured approach
    # normal. Only try again with a visible mouth and a remeasured grasp.
    f = arm.ctx.current
    remaining = min(600 - arm.ticks, f.max_steps - f.ref.step if f.max_steps else 600)
    if remaining < 100 or abs(f.fingers_m.sum() - task.peg.size[1]) > .45 * task.peg.size[1]:
        return
    normal = slot.axes[:, 0]
    depth = (f.tcp[:3] + aim @ grip[0] - slot.center) @ normal
    clear = f.tcp[:3] - (depth + .035) * normal
    back = arm.line(f.tcp[:3], clear, aim, f.joints, spacing=.004)
    fresh = observe_views(arm, back, task, prior=slot, step=.0016, settle=6)
    require(fresh is not None and np.linalg.norm(fresh.center - slot.center) < .003, 'lost aperture on withdrawal')
    grip = measure_grip(arm, task)
    stroke(arm, task, fresh, grip, .0005)


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    stage = 'interpret'
    try:
        arm = Arm(ctx)
        try:
            task = interpret(ctx.demo_frames, ctx.current)
        except InsufficientEvidence:
            arm.settle(3)
            task = interpret(ctx.demo_frames, ctx.current, reobserved=True)
        stage = 'pickup'
        pickup(arm, task)
        stage = 'inspect'
        slot = inspect_face(arm, task)
        stage = 'insert'
        insert(arm, task, slot)
    except EpisodeEnded:
        pass
    except InsufficientEvidence as exc:
        return {'stage': stage, 'reason': str(exc)}
    return {'stage': stage}
