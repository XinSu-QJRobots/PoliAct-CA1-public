"""Remember the demonstrated object and repeat only verified lifts."""
from dataclasses import replace
import re

import numpy as np
from poliact.runtime import EpisodeContext
from poliact.perception.geometry import top_down
from poliact.control import press_contact, inspect_workspace

from .memory import remember
from .grip import axes, select
from .vision import View, button
from .live import Population

ACTION_SPACE = 'joint_servo'


def repetitions(goal):
    words = 'zero one two three four five six seven eight nine ten'.split()
    names = {w:i for i,w in enumerate(words)}
    names.update(once=1,twice=2,thrice=3,single=1)
    pattern = (r'\b(once|twice|thrice)\b|\b(\d+|'+'|'.join(names)+
               r')\s+(?:more\s+)?(?:times?|repetitions?|cycles?|lifts?|picks?)\b')
    text = goal.lower()
    actions = r'\b(pick|lift|place|lower|release|grasp|raise|repeat|put|set|retrieve|repick|press|tap|push|hit|button)\w*\b'
    counts = []
    for match in re.finditer(pattern,text):
        before = text[:match.start()]
        if re.search(r'\b(?:not|never)\s*$',before):
            continue
        # Bind the count to the closest preceding action, so that an
        # explicit press count cannot override a retrieval count.
        local = re.split(r'[,.;]|\b(?:after|before|then|finally|prior to|following)\b',before)[-1]
        verbs = re.findall(actions,local)
        if not verbs:
            suffix = re.split(r'[,.;]|\b(?:after|before|then|finally|prior to|following)\b',text[match.end():])[0]
            verbs = re.findall(actions,suffix)[:1]
        if verbs and verbs[-1] in ('press','button','tap','push','hit'):
            continue
        key = match.group(1) or match.group(2)
        counts.append(int(key) if key.isdigit() else names[key])
    return counts[-1] if counts else 1


def clear_path(frame, start, end, z):
    # Include tall obstructions visible overhead even if they hide the
    # relevant part of the work surface from the front camera.
    view = View(frame.cameras['wrist'])
    p = view.points(*np.nonzero((view.z > z-.07) & (view.z < frame.tcp[2]-.05)))
    segment = end-start
    u = (p[:,:2]-start) @ segment / max(1e-8,segment @ segment)
    near = np.linalg.norm(p[:,:2]-start-u.clip(0,1)[:,None]*segment,axis=1)<.08
    return max(z,p[near,2].max()+.07) if near.any() else z


def stable(ctx, tracks):
    """Follow residual settling or a rolling release until motion subsides."""
    samples = []
    tracks.moving = False
    dt = ctx.current.control_dt
    window = max(4,round(.35/dt))
    misses = 0
    for _ in range(min(int(5/dt),max(0,ctx.current.steps_left-105))):
        part = tracks.update(ctx)
        if part is None or len(part.cloud)<4:
            samples.clear()
            misses += 1
            if misses>window:
                return None
        else:
            misses = 0
            samples.append(part.xyz)
            if len(samples)>=window:
                recent = np.array(samples[-window:])
                if np.linalg.norm(recent-recent.mean(0),axis=1).max()<.0013:
                    tracks.moving = np.linalg.norm(recent[-1]-recent[0])>.0015
                    return part
            # Small calibration variations can keep the extrema apart
            # indefinitely. On a longer history, check dispersion and drift
            # separately and require the current measurement to agree.
            if len(samples)>=2*window:
                data = np.array(samples[-2*window:])
                radius = np.linalg.norm(data-np.median(data,axis=0),axis=1)
                drift = np.linalg.norm(data[:window].mean(0)-data[window:].mean(0))
                if drift < .0016 and max(radius[-1],np.percentile(radius,90)) < .0025:
                    return part
                interpolated = np.linspace(data[0],data[-1],len(data))
                if np.max(np.linalg.norm(data-interpolated,axis=1))<.0016:
                    tracks.moving = True
                    return part
            if len(samples)>=4*window:
                data = np.array(samples[-4*window:])
                center = data.mean(0)
                drift = np.linalg.norm(data[:2*window].mean(0)-data[2*window:].mean(0))
                radius = np.linalg.norm(data-center,axis=1)
                # Fuse bounded, zero-drift jitter over several observation
                # windows. Keep the measured outline of the latest view.
                if drift<.002 and max(radius[-1],np.percentile(radius,90))<.22*tracks.scene.scale:
                    return replace(part,xyz=center,cloud=part.cloud+center-part.xyz)
                # Persistent measured motion needs visual servoing instead
                # of further waiting for a stationary state.
                tracks.moving = True
                return part
        ctx.hold(1,1)
    return None


def move(ctx, xy, z, yaw, grip, step=.025):
    ctx.move(np.r_[xy,z], top_down(yaw), gripper=grip, max_step_m=step,
             tolerance_m=.003, rotation_tolerance_rad=.04, max_ticks=85)


def attached(frame):
    # At the summit require depth between the pads, well above the table.
    width = frame.fingers_m.sum()
    if width < .004 or width > .073:
        return False
    for cam in frame.cameras.values():
        v = View(cam)
        p = v.points(*np.nonzero(np.abs(v.z-frame.tcp[2]) < .035))
        u,w = ((p[:,:2]-frame.tcp[:2]) @ axes(frame.tcp[5])).T
        if np.count_nonzero((abs(u)<.016) & (abs(w)<.4*width)) >= 8:
            return True
    return False


def verified_lift(frames, scene):
    # Inspect the whole elevated part of the carry. Loss of depth just
    # at the apex need not erase successful observations on the ascent.
    elevated = [f for f in frames if f.tcp[2]>scene.floor+scene.height+.04]
    if not elevated or max(f.tcp[2] for f in elevated)<scene.floor+scene.height+.07:
        return False
    held = [f for f in elevated if .004<f.fingers_m.sum()<.073]
    if not held or max(f.tcp[2] for f in held)<scene.floor+scene.height+.07:
        return False
    if any(attached(f) for f in held[::-2]):
        return True
    # A sustained, symmetric nonzero aperture under continuous closing
    # effort during vertical travel is independent proprioceptive evidence.
    widths = np.array([f.fingers_m for f in elevated])
    return bool(len(held)==len(elevated) and len(held)>=4 and
                np.ptp(widths.sum(1))<.003 and np.max(abs(widths[:,0]-widths[:,1]))<.004 and
                np.ptp([f.tcp[2] for f in held])>.025)


def cycle(ctx, tracks, part, xy, yaw, high):
    scene = tracks.scene
    move(ctx,xy,high,yaw,1)
    check = tracks.update(ctx)
    if check is None or (not tracks.moving and np.linalg.norm(check.xyz-part.xyz)>.005):
        check = stable(ctx,tracks)
        if check is None:
            return False
    if tracks.moving:
        # Reacquire on the descent. Follow only current observations,
        # preserving the measured displacement of the pinch from the center.
        offset = xy-part.xy
        for gap in (.065,.025):
            move(ctx,check.xy+offset,check.xyz[2]+gap,yaw,1,.018)
            check = tracks.update(ctx)
            if check is None:
                move(ctx,ctx.current.tcp[:2],high,yaw,1)
                return False
        xy = check.xy+offset
    else:
        xy = xy+check.xy-part.xy
    contact = scene.floor+.53*(check.xyz[2]-scene.floor)
    move(ctx,xy,contact,yaw,1,.018)
    ctx.hold(9,-1)
    start = len(ctx.exec_frames)
    if ctx.current.fingers_m.sum() >= .004:
        move(ctx,xy,high,yaw,-1,.018)
        ctx.hold(4,-1)
        if ctx.current.fingers_m.sum() >= .004:
            move(ctx,xy,contact+.003,yaw,-1,.014)
    captured = verified_lift(ctx.exec_frames[start:],scene)
    tracks.update(ctx,carrying=True)
    tracks.release(ctx.current)
    ctx.hold(9,1)
    for _ in range(3):
        if ctx.current.fingers_m.sum()>=.055:
            break
        ctx.hold(5,1)
    # Maintain opening through the retreat in case a fingertip is loaded.
    move(ctx,xy,high,yaw,1,.022)
    if ctx.current.fingers_m.sum()<.055:
        ctx.hold(8,1)
        if ctx.current.fingers_m.sum()<.055:
            return None
    return captured


def press_site(ctx, scene, cap, history=None):
    if history is None:
        history = []
    for _ in range(4):
        measured = button(ctx.current,scene.floor)
        if measured is not None:
            span = np.sqrt(max(cap.area,measured.area))
            if np.linalg.norm(measured.xyz-cap.xyz)<.4*span:
                return measured
            # A clipped cap can move the initial estimate off center.
            # Two agreeing close views supersede the old measurement.
            if any(np.linalg.norm(measured.xyz-q.xyz)<.15*span for q in history):
                return measured
            history.append(measured)
        ctx.hold(1,1)
    return None


def finish(ctx, scene, initial, high):
    cap = scene.control
    if cap is None:
        inspect_workspace(ctx,step_reserve=65)
        cap = button(ctx.current,scene.floor)
    if cap is None:
        return
    clearance = clear_path(initial,ctx.current.tcp[:2],cap.xy,high)
    if clearance > high:
        move(ctx,ctx.current.tcp[:2],clearance,ctx.current.tcp[5],1)
        move(ctx,cap.xy,clearance,0,1)
    history = []
    for z in (high,high+.07):
        move(ctx,cap.xy,z,0,1)
        measured = press_site(ctx,scene,cap,history)
        if measured is not None:
            press_contact(ctx,measured.xyz,hover_m=.05,overtravel_m=.015,contact_hold_ticks=3)
            return


def acquire(ctx, tracks, high, missed):
    scene = tracks.scene
    for attempt in range(3):
        tracks.recovering = attempt>0
        if attempt and ctx.current.steps_left<155:
            break
        if attempt==1:
            move(ctx,ctx.current.tcp[:2],high+.13,ctx.current.tcp[5],1)
        if attempt==2:
            inspect_workspace(ctx,step_reserve=125)
        part = stable(ctx,tracks)
        if part is None:
            continue
        far = np.linalg.norm(part.xy-ctx.current.tcp[:2])>scene.scale
        if far or ctx.current.tcp[2]>high+.02 or len(part.cloud)<25:
            # Use the latest legal measurement to get a closer view before
            # resorting to an outline grasp on a sparse cloud.
            z = high if len(part.cloud)>=25 else scene.floor+scene.height+.075
            move(ctx,part.xy,z,ctx.current.tcp[5],1)
            part = stable(ctx,tracks)
            if part is None:
                continue
        grasp = select(part,tracks.obstacles(),ctx.current.tcp[5],missed)
        if grasp is not None:
            tracks.recovering = False
            tracks.after_release = False
            return part,grasp
    return None


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()
    required = repetitions(ctx.current.goal)
    scene, target = remember(ctx)
    initial = ctx.current
    tracks = Population(scene,target,initial)
    tracks.cursor = len(ctx.exec_frames)
    high = scene.floor + max(.17,scene.height+.12)
    clearance = clear_path(initial,initial.tcp[:2],target.xy,high)
    if clearance > high:
        move(ctx,target.xy,clearance,0,1)
    move(ctx,target.xy,high,0,1)
    done, missed = 0, None
    attempts = []
    while done < required and len(attempts)<required+2 and ctx.current.steps_left>115:
        plan = acquire(ctx,tracks,high,missed)
        if plan is None:
            break
        part,(xy,yaw) = plan
        success = cycle(ctx,tracks,part,xy,yaw,high)
        attempts.append([part.xyz.tolist(),yaw,success])
        if success is None:
            break
        done += int(success)
        missed = None if success else yaw
    if done == required and ctx.current.steps_left>25:
        finish(ctx,scene,initial,high)
    return {'summary':ctx.summary(),'attempts':attempts,'completed':done,'requested':required}
