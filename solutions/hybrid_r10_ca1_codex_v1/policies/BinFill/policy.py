"""Closed-loop cube collection with visual confirmation at pickup and release."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr
from poliact.runtime import EpisodeContext
from poliact.contracts import EpisodeEnded, NeedObservation
from poliact.control import press_contact, inspect_workspace
from poliact.perception.geometry import top_down

from .vision import (layout, cubes, near_face, square_angle, fixture_visible,
                     opening_clear, axes, falling_center, spill_seen, contents, new_contents)
from .plan import quotas, match, select, sweep_clear, supported

ACTION_SPACE = 'joint_servo'


def move(ctx, xyz, yaw, grip, tol=.006, step=.040):
    return ctx.move(xyz, top_down(yaw), gripper=grip, max_ticks=100,
                    tolerance_m=tol, max_step_m=step, rotation_tolerance_rad=.055)


def lift(ctx, height, grip):
    tcp = ctx.current.tcp
    if tcp[2] < height - .005:
        move(ctx, np.r_[tcp[:2], height], tcp[5], grip, step=.019)


def track_to_grasp(ctx, scene, cube, velocity, yaw):
    """Follow a measured top from the front camera into the wrist view."""
    start = ctx.current
    dt = start.control_dt
    xy = cube.xy
    hover = cube.top + .075
    # Estimate the time to an above-surface staging point, including the
    # change in travel distance as the belt moves. Reacquire before descent.
    travel = 0.
    for _ in range(4):
        distance = np.linalg.norm(np.r_[xy + velocity * travel, hover] - start.tcp[:3])
        travel = max(distance / .31, abs(yaw - start.tcp[5]) / .78)
    move(ctx, np.r_[xy + velocity * travel, hover], yaw, 1)
    ref_time = start.ref.time_s
    previous = None
    support = cube.top - cube.side
    for _ in range(35):
        obs = ctx.current
        views = {v: cubes(obs, support, v) for v in ('wrist', 'front')}
        tcp = obs.tcp
        elapsed = obs.ref.time_s - ref_time
        search = xy + velocity * elapsed
        contact_z = cube.top - .49 * cube.side
        close_range = tcp[2] < cube.top + .034
        if close_range:
            for view in ('wrist', 'front'):
                reading = near_face(obs, cube, view=view)
                if reading is not None and np.linalg.norm(reading - search) <= .017:
                    xy = reading
                    break
            else:
                return False
        else:
            radius = min(.055, .012 + .025 * elapsed)
            fresh = None
            for choices in views.values():
                fresh = match(choices, cube.color, search, radius)
                if fresh is not None:
                    break
            if fresh is None:
                return False
            xy = fresh.xy
            yaw += square_angle(fresh.yaw - yaw)
            cube.yaw = fresh.yaw
            if elapsed > .4:
                velocity = (xy - cube.xy) / elapsed
        ref_time = obs.ref.time_s
        offset = np.linalg.norm(xy - tcp[:2])
        aligned = offset < .010 and abs(square_angle(yaw - tcp[5])) < .10
        if abs(support - scene.surface) < .002 and not supported(scene, xy, yaw, cube.side):
            return False
        if not sweep_clear(scene, cube, xy, yaw, views, previous):
            return False
        previous = xy, views
        if close_range and aligned and abs(tcp[2] - contact_z) < .0035:
            ctx.act(np.r_[xy + velocity * dt * 2.6, contact_z, top_down(yaw), -1])
            ctx.hold(4, -1)
            return .59 * cube.side < ctx.current.fingers_m.sum() < 1.32 * cube.side
        z = contact_z if aligned or close_range else max(tcp[2], cube.top + .035)
        # For a joint servo the achieved translation is about 40% of a
        # small Cartesian command per tick. Give lateral tracking its own
        # step limit so that descent cannot consume its motion budget.
        delta = xy + velocity * dt * 2.6 - tcp[:2]
        lateral = tcp[:2] + delta * min(1., .026 / max(np.linalg.norm(delta), 1e-6))
        vertical = tcp[2] + np.clip(z - tcp[2], -.023, .023)
        ctx.act(np.r_[lateral, vertical, top_down(yaw), 1])
    return False


def attached(obs, cube):
    width = obs.fingers_m.sum()
    if .59 * cube.side < width < 1.32 * cube.side:
        for view in ('wrist', 'front'):
            pose = near_face(obs, cube, held=True, orientation=True, view=view)
            if pose is not None:
                return pose
    return None


def clearance(scene, cube, pose):
    """Worst signed margin of the four projected corners at the inner lip."""
    xy, angle = pose
    offset = abs((xy - scene.rim[:2]) @ axes(scene.rim_yaw))
    radius = .5 * cube.side * abs(axes(angle - scene.rim_yaw)).sum(axis=1)
    return float(np.min(scene.opening - offset - radius))


def carry(ctx, scene, cube):
    """Transport with closed jaws. No release commands in this recovery stage."""
    height = scene.rim[2] + .115
    lift(ctx, height, -1)
    for _ in range(3):
        if attached(ctx.current, cube) is not None:
            break
        ctx.hold(1, -1)
    else:
        return False
    center = scene.rim[:2]
    # Preserve wrist range on generous openings. Align to the actual rim on
    # tight ones, then check the observed held orientation before release.
    yaw = scene.rim_yaw if scene.opening.min() < .71 * cube.side + .007 else 0.
    move(ctx, np.r_[center, height], yaw, -1, tol=.004, step=.032)
    missing = corrections = 0
    while missing <= 3 and corrections <= 3:
        ctx.hold(2, -1)
        pose = attached(ctx.current, cube)
        if pose is None or not fixture_visible(ctx.current, scene.rim, .75 * scene.span):
            missing += 1
            if missing == 2:
                height += .025
                lift(ctx, height, -1)
            continue
        xy, angle = pose
        if clearance(scene, cube, pose) >= .003 and np.linalg.norm(xy - center) < .006:
            return True
        if corrections >= 3:
            break
        aim = ctx.current.tcp[:2] + center - xy
        yaw = ctx.current.tcp[5] + square_angle(scene.rim_yaw - angle)
        move(ctx, np.r_[aim, height], yaw, -1, tol=.002, step=.009)
        corrections += 1
    return False


@dataclass(eq=False)
class Unconfirmed:
    cube: object
    prior: np.ndarray
    probability: float = 0.
    later: bool = False


def passage_probability(scene, cube, pose, velocity):
    """Estimate passage from this release alone if post-drop views fail.

    Integrate lateral uncertainty over the measured clear opening. Allow a
    tenth of a side for jaw slip and the motion during a gravity-driven fall.
    """
    if pose is None:
        return 0.
    xy, angle = pose
    offset = (xy - scene.rim[:2]) @ axes(scene.rim_yaw)
    radius = .5 * cube.side * abs(axes(angle - scene.rim_yaw)).sum(axis=1)
    bounds = scene.opening - radius
    if bounds.min() <= 0:
        return 0.
    sigma = np.hypot(.1 * cube.side, velocity)
    mass = ndtr((bounds - offset) / sigma) - ndtr((-bounds - offset) / sigma)
    return float(np.prod(mass))


def outstanding(obs, scene, remaining, pending):
    """Reserve one unit per unresolved drop without claiming completion."""
    for item in pending.copy():
        # Later same-color arrivals invalidate the area comparison entirely.
        # No part of another cube's visible footprint can settle this event.
        if (not item.later and new_contents(obs, scene, item.cube, item.prior)
                and opening_clear(obs, scene, item.cube.color)):
            remaining[item.cube.color] -= 1
            pending.remove(item)
    return remaining - Counter(item.cube.color for item in pending)


def deposit(ctx, scene, cube, velocity):
    """Restart staging only while holding. Never repeat an uncertain release."""
    start = len(ctx.exec_frames)
    prior = contents(ctx.current, scene, cube)
    for _ in range(2):
        try:
            if carry(ctx, scene, cube):
                break
        except NeedObservation:
            pass
        if ctx.current.steps_left < 12:
            return None
        ctx.hold(2, -1)
        if ctx.current.fingers_m.sum() < .5 * cube.side:
            # The TCP can have completed its transit after losing the cube.
            # Locate the first empty-jaw frame, not merely the end pose.
            lost = next((i for i in range(start, len(ctx.exec_frames))
                         if ctx.exec_frames[i].fingers_m.sum() < .5 * cube.side),
                        len(ctx.exec_frames) - 1)
            if np.linalg.norm(ctx.exec_frames[lost].tcp[:2] - scene.rim[:2]) > .6 * scene.span:
                return False
            ctx.hold(6, 1)
            baseline = ctx.exec_frames[max(0, lost - 1)]
            if spill_seen(baseline, ctx.exec_frames[lost:], scene, cube, velocity, slip=True):
                return False
            if (new_contents(ctx.current, scene, cube, prior)
                    and opening_clear(ctx.current, scene, cube.color)):
                return True
            return Unconfirmed(cube, prior)
    else:
        return None
    prior = np.vstack([prior, contents(ctx.current, scene, cube)])
    held_pose = attached(ctx.current, cube)
    tcp = ctx.current.tcp
    speed = np.linalg.norm(tcp[:2] - ctx.exec_frames[-2:][0].tcp[:2]) / ctx.current.control_dt
    drift = speed * np.sqrt(2 * max(0., tcp[2] - scene.rim[2]) / 9.81)
    ctx.hold(8, 1)
    after = ctx.exec_frames[-8:]
    trajectory = [falling_center(o, scene, cube) for o in after]
    descent = [i for i, point in enumerate(trajectory) if point is not None]
    # Match the exterior at the last centered descent. By then the jaws
    # have opened, exposing surfaces previously hidden behind the hand.
    last = descent[-1] if descent else 0
    if spill_seen(after[last], after[last + 1:], scene, cube, velocity):
        # Keep the quota open and re-detect from both support surfaces.
        return False
    centered = bool(descent) and clearance(scene, cube, trajectory[last]) >= 0
    for check in range(3):
        if ctx.current.fingers_m.sum() > .068 and opening_clear(ctx.current, scene, cube.color):
            if centered or new_contents(ctx.current, scene, cube, prior):
                return True
        if check == 1:
            lift(ctx, scene.rim[2] + .16, 1)
        ctx.hold(2, 1)
    if ctx.current.fingers_m.sum() > .068:
        pose = trajectory[last] if descent else held_pose
        return Unconfirmed(cube, prior, passage_probability(scene, cube, pose, drift))
    return None


def stop(ctx, scene):
    for height in (.095, .14, .065):
        if ctx.current.steps_left <= 0:
            return
        first = len(ctx.exec_frames)
        try:
            move(ctx, np.r_[scene.button[:2], scene.button[2] + height], 0., -1)
            if not fixture_visible(ctx.current, scene.button, scene.button_size * .85, button=True):
                continue
            press_contact(ctx, scene.button, approach_path='direct', overtravel_m=.010,
                          max_ticks=min(75, ctx.current.steps_left), role='once')
            return
        except NeedObservation:
            # Only restage if every executed pose remained above contact.
            if any(o.tcp[2] < scene.button[2] + .020 for o in ctx.exec_frames[first:]):
                return


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()
    remaining = quotas(ctx.current.goal)
    landmarks = {}
    scene = layout(ctx.current, landmarks)
    events = []
    misses = []
    for _ in range(6):
        if scene is not None:
            break
        ctx.hold(1, 1)
        scene = layout(ctx.current, landmarks)
    if not remaining or scene is None:
        return {'summary': ctx.summary(), 'error': 'unclear instruction or fixtures'}
    pending = []
    checks = 0
    idle_since = ctx.current.ref.time_s
    inspected = True  # already at the initial vantage
    try:
        with ctx.control_deadline(ctx.current.max_steps):
            while sum(remaining.values()) and ctx.current.steps_left > 0:
                safe = outstanding(ctx.current, scene, remaining, pending)
                if not safe:
                    if not pending:
                        break
                    if checks >= 3 or ctx.current.steps_left <= 65:
                        # Final MAP choice, after exhausting new observations.
                        # Each event is decided from its own physical release.
                        for item in pending:
                            if item.probability > .5:
                                remaining[item.cube.color] -= 1
                            events.append(['resolved', item.cube.color, item.probability])
                        pending.clear()
                        checks = 0
                        continue
                    # Seek an independent view after all unambiguous work.
                    height = scene.rim[2] + (.14, .19, .12)[checks]
                    yaw = (0., .45, -.45)[checks]
                    checks += 1
                    move(ctx, np.r_[scene.rim[:2], height], yaw, 1)
                    ctx.hold(2, 1)
                    continue
                if ctx.current.steps_left <= 65:
                    break
                chosen = select(ctx, scene, safe, misses)
                if chosen is None:
                    chosen = select(ctx, scene, safe, misses, 'wrist')
                if chosen is None and scene.belt is not None:
                    for view in ('front', 'wrist'):
                        chosen = select(ctx, scene, safe, misses, view, table=True)
                        if chosen is not None:
                            break
                if chosen is None:
                    # The hand over a near rim can obscure a large part of
                    # the table. Raise it once to expose the far side again.
                    if scene.belt is None and ctx.current.tcp[2] < scene.table + .25:
                        lift(ctx, scene.table + .30, 1)
                    elif (not inspected and ctx.current.ref.time_s - idle_since > 1.5
                          and ctx.current.steps_left > 160):
                        inspect_workspace(ctx, step_reserve=120)
                        inspected = True
                    ctx.hold(5, 1)
                    continue
                cube, velocity, yaw = chosen
                source = ctx.current
                success = False
                try:
                    if track_to_grasp(ctx, scene, cube, velocity, yaw):
                        success = None
                        success = deposit(ctx, scene, cube, velocity)
                except NeedObservation as exc:
                    events.append(str(exc)[:160])
                if success is None:
                    width = ctx.current.fingers_m.sum()
                    if .5 * cube.side <= width <= .068:
                        # Without a verified empty hand a new pick is unsafe.
                        break
                    success = Unconfirmed(cube, contents(source, scene, cube))
                uncertain = isinstance(success, Unconfirmed)
                events.append([source.ref.step, cube.color, ctx.current.ref.step,
                               'pending' if uncertain else success])
                if success:
                    for item in pending:
                        if item.cube.color == cube.color:
                            item.later = True
                    if uncertain:
                        pending.append(success)
                        ctx.hold(2, 1)
                    else:
                        remaining[cube.color] -= 1
                else:
                    misses.append((cube.color, cube.xy, source.ref.time_s, yaw))
                    ctx.hold(3, 1)
                    lift(ctx, scene.rim[2] + .115, 1)
                idle_since = ctx.current.ref.time_s
                inspected = False
            if not sum(remaining.values()) and ctx.current.steps_left > 0:
                stop(ctx, scene)
    except EpisodeEnded:
        pass
    except NeedObservation as exc:
        events.append(str(exc)[:160])
    return {'summary': ctx.summary(), 'events': events, 'remaining': dict(remaining)}
