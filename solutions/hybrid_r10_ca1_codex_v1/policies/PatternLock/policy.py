"""Observe both boards, then servo the measured shaft along the pattern."""
import numpy as np

from poliact.runtime import EpisodeContext
from poliact.contracts import EpisodeEnded, NeedObservation

from .board import active, cap_state
from .pattern import Drawing
from .stick import rotation

ACTION_SPACE = 'joint_servo'


def signals(obs, board, key, patch):
    wrist = board.patch(key, obs.cameras['wrist'])
    return {'front': cap_state(obs, patch), 'wrist': cap_state(obs, wrist, 'wrist')}


def registered(states, baseline):
    """Compare only measurements with identical camera and cap references."""
    changed = False
    for view, state in states.items():
        if state is None:
            continue
        if not active(state):
            baseline[view] = state
        elif view in baseline:
            color, lift = state - baseline[view]
            changed |= bool((state[0] > .22 and color > .14) or
                            (state[1] > .14 and lift > .1))
    return changed


def trace(ctx, drawing, contact_log=None):
    obs_start = ctx.current
    dt = obs_start.control_dt
    rpy = drawing.orientation.as_euler('xyz')
    extension = drawing.orientation.apply(drawing.stick.end)
    first = drawing.target(drawing.path[0])
    board = drawing.board
    if drawing.stick.tip(obs_start.tcp)[2] > first[2] + board.radius:
        stage = first + [0, 0, 2 * board.radius]
        ctx.move(stage - extension, rpy, tolerance_m=.005, max_step_m=.022,
                 rotation_tolerance_rad=.025, max_ticks=110)
    completed = 0
    history, last_contact, dwell = [], {}, []
    for key in drawing.path:
        patch = board.patch(key)
        target = drawing.target(key)
        distance = np.linalg.norm(target - drawing.stick.tip(ctx.current.tcp))
        nominal = int(np.ceil((distance / .075 + 1.5) / dt))
        # Allow extra time for transient stalls with reduced IK increments.
        limit = min(ctx.summary()['steps_left'], 2 * nominal)
        near_time = 0.
        refined = False
        evidence = False
        seated_time = 0.
        obscured_contact = False
        settling = max(.2, np.median(dwell) if dwell else 0.)
        baseline = {}
        # A later stroke can hide the resting cap in both cameras. Keep
        # pre-motion references for first visits. A revisit needs fresh
        # evidence after the earlier activation has faded.
        previous = last_contact.get(key)
        hidden = False
        if previous is None:
            registered(signals(obs_start, board, key, patch), baseline)
        else:
            # The cap can reset during an intervening stroke.
            for frame in history[previous:]:
                states = signals(frame, board, key, patch)
                hidden |= all(s is None for s in states.values())
                registered(states, baseline)
        for tick in range(limit):
            obs = ctx.current
            tip = drawing.stick.tip(obs.tcp)
            delta = target - tip
            if obs.terminal or ctx.summary()['steps_left'] <= 0:
                return completed
            states = signals(obs, board, key, patch)
            hidden |= all(s is None for s in states.values())
            raised_red = any(s is not None and s[0] > .22 and s[1] > .14
                             for s in states.values())
            confirmed = registered(states, baseline)
            error = np.linalg.norm(delta)
            # Some sequences start with the tip already on a raised red dot.
            if not completed and not tick and raised_red:
                confirmed = True
            # Capture short cues immediately. The settling check gates
            # departure, never acquisition of evidence. On return visits
            # distinguish a renewed highlight from the previous one.
            if error < .12 * board.radius:
                renewed = previous is None
                if previous is not None:
                    age = (len(history) - previous) * dt
                    renewed = age > drawing.persistence if drawing.persistence else hidden
                if renewed and (raised_red or (hidden and not baseline and
                                               any(active(s) for s in states.values()))):
                    evidence = True
            # The shaft can hide the whole flash. Conserve physical contact
            # evidence separately from the cap readings. Check measured
            # position, height and verticality for an uninterrupted hold on
            # this already localized static dot. A visible inactive cap
            # throughout the hold is distinct from a missed observation.
            upright = rotation(obs.tcp).apply(drawing.stick.axis)[2] > np.cos(.05)
            if upright and error < .1 * board.radius:
                seated_time += dt
                obscured_contact |= all(s is None for s in states.values())
                if obscured_contact and seated_time >= settling + dt:
                    evidence = True
            else:
                seated_time = 0.
                obscured_contact = False
            if error < .35 * board.radius:
                if confirmed or (evidence and near_time >= settling):
                    break
                near_time += dt
            else:
                near_time = 0.
            if not refined and not obscured_contact and (near_time >= .55 or tick == nominal):
                # An unlit cap after settling warrants a new measurement
                # before continuing the bounded descent at this vertex.
                center = board.refine(key, obs.cameras['wrist'])
                refined = True
                if center is not None:
                    # Keep the registration patch and its height reference
                    # fixed to the same geometry as the resting measurements.
                    target = center + [0, 0, drawing.gap]
                    delta = target - tip
                    near_time = 0.
            # Re-anchor at the measured pose so tracking lag cannot accumulate.
            speed = .38 if tick < nominal else .19
            aim = tip + delta * min(1., speed * dt / max(np.linalg.norm(delta), 1e-8))
            # If a cap has not activated after settling, ease down by at
            # most a quarter radius. Time alone never advances the path.
            correction = np.clip(near_time - .4, 0., .5) * .5 * board.radius
            aim[2] = max(target[2] - (0. if raised_red or obscured_contact else correction),
                         tip[2] - .2 * dt)
            history.append(obs)
            ctx.act(np.r_[aim - extension, rpy, 0.])
        else:
            if not evidence:
                # A visibly untouched vertex cannot be skipped.
                return completed
        if contact_log is not None:
            contact_log.append('visual' if confirmed else 'inferred')
        last_contact[key] = len(history)
        dwell.append(near_time)
        completed += 1
    return completed


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()
    result = {}
    try:
        drawing = Drawing.transfer(ctx.demo_frames, ctx.current, ctx)
        result['vertices'] = len(drawing.path)
        # Records decisions made before the terminal simulator transition.
        result['contact_decisions'] = []
        trace(ctx, drawing, result['contact_decisions'])
    except EpisodeEnded:
        pass
    except NeedObservation as exc:
        result['uncertainty'] = str(exc)
    return {'summary': ctx.summary(), **result}
