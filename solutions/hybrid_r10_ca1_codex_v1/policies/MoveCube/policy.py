import numpy as np
from poliact.runtime import EpisodeContext
from poliact.contracts import NeedObservation, EpisodeEnded, ActionRejected
from .vision import Scene, demonstration
from .motion import Arm, NewTrial, simple
from .impact import impact
from .tools import manipulate, cube

ACTION_SPACE = 'joint_servo'


def initialize(ctx, kind, reference):
    home = ctx.current.tcp.copy()
    prior = []
    for attempt in range(4):
        scene = None
        try:
            scene = Scene(ctx.current)
            scene.reference = reference
            if reference is not None:
                scene.tool(kind, reference, prior)
                # Corroborate close scores at the pose that actually sees the
                # candidates, independently of the view-search budget.
                for _ in range(2):
                    if not scene.needs_confirmation:
                        break
                    prior.append(scene)
                    ctx.hold(2, 1)
                    try:
                        check = Scene(ctx.current)
                        check.reference = reference
                        check.tool(kind, reference, prior)
                        scene = check
                    except NeedObservation:
                        continue
            arm = Arm(ctx, scene)
            arm.home = home[:3]
            return arm
        except NeedObservation:
            if attempt == 3:
                raise
            if scene is not None:
                prior.append(scene)
            if attempt == 0 and scene is None:
                ctx.hold(2, 1)
            else:
                # Move the wrist camera laterally at the initial observation height.
                offset = ctx.current.cameras['wrist'].camera_to_world[:3, 0]
                ctx.move(home[:3]+offset*(.055 if attempt % 2 == 0 else -.055), home[3:],
                         gripper=1, max_ticks=36, max_step_m=.012)


def execute(ctx, kind, reference, memory):
    arm = initialize(ctx, kind, reference)
    print('operation', kind, arm.scene.cube, arm.scene.goal, 'limit', arm.frame.max_steps)
    for attempt in range(3):
        try:
            if kind in ('ball', 'cue'):
                impact(arm, kind, memory)
                return
            if kind in ('hook', 'poke', 'scoop'):
                manipulate(arm, kind)
            elif kind == 'carry' and arm.loaded:
                arm.go(arm.scene.goal, .15)
                arm.go(arm.scene.goal, .031)
                arm.clamp(1)
            else:
                simple(arm, kind)
            pos, top = cube(arm, arm.scene.goal)
            if np.linalg.norm(pos-arm.scene.goal) < .28*arm.scene.height and top < 1.5*arm.scene.height:
                arm.wait(16)
                pos, top = cube(arm, arm.scene.goal)
                if np.linalg.norm(pos-arm.scene.goal) < .28*arm.scene.height and top < 1.5*arm.scene.height:
                    return
        except (NeedObservation, ActionRejected) as error:
            print('interrupted', str(error), arm.frame.ref.step, arm.frame.tcp, arm.frame.fingers_m)
        if attempt == 2 or arm.remaining < 20:
            break
        if not arm.loaded or kind == 'bar':
            # Reacquire the full execution scene after a failed pickup or release.
            arm.withdraw()
            arm = initialize(ctx, kind, reference)
        else:
            arm.wait(3)
    if kind in ('ball', 'cue') and arm.remaining > 0:
        # An unsuccessful first trial may still transition to a new scene.
        arm.wait(arm.remaining)


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()
    # Identity and method persist. Positions, geometry, clutter, and timings
    # can all change across the demonstration and execution boundary.
    try:
        kind, reference = demonstration(ctx.demo_frames)
    except NeedObservation as error:
        return {'stop': str(error)}
    memory = {}
    for _ in range(2 if kind in ('ball', 'cue') else 1):
        try:
            execute(ctx, kind, reference, memory)
        except EpisodeEnded:
            break
        except NewTrial:
            continue
        except (NeedObservation, ActionRejected) as error:
            print('stop', str(error), ctx.current.ref.step, ctx.current.tcp)
        break
    return {'operation': kind}
