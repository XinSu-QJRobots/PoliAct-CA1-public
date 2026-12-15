"""Associate top surfaces through the demonstration and into the live scene."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .vision import Scene, View
from .grip import axes


def contact_center(frames, release, scene):
    """Estimate the offset of a held piece from the jaw midpoint."""
    lifted = max(frames,key=lambda f:f.tcp[2])
    if 'wrist' not in lifted.cameras or lifted.tcp[2]-scene.floor < 2*scene.height:
        return release
    view = View(lifted.cameras['wrist'])
    mask = view.clear_pads(abs(view.z-lifted.tcp[2])<scene.height,lifted)
    pts = view.points(*np.nonzero(mask))
    local = (pts[:,:2]-lifted.tcp[:2]) @ axes(lifted.tcp[5])
    inside = (abs(local[:,1])<lifted.fingers_m.mean()) & (abs(local[:,0])<scene.scale)
    if inside.sum()<8:
        return release
    # The overhead camera can crop one end of the grasp. Use the midpoint
    # between the observed material and the center of the pinch.
    shift = np.median(local[inside],axis=0) @ axes(frames[-1].tcp[5]).T
    return release + .5*shift


def transfer(frames):
    # Bracket the demonstrated carry using measured finger travel and lift.
    widths = np.array([f.fingers_m.sum() for f in frames])
    closed = widths < (widths.min()+widths.max())/2
    actions = np.flatnonzero(np.diff(np.r_[False, closed, False])).reshape(-1,2)

    def lift(pair):
        i,j = pair
        return max(f.tcp[2] for f in frames[i:j])-frames[i].tcp[2]

    i, j = max(actions, key=lift)
    return i, frames[j-1].tcp[:2], j


def release_cost(p, released, scene):
    # A soft displacement cost accommodates sliding while hidden.
    return np.linalg.norm(p.xy-released)/scene.scale + .6*abs(np.log(p.area/scene.area))


def release_index(seen, released, scene):
    # Prefer to extend the observation for a peripheral or near-tied onset.
    if not seen:
        return None
    cost = np.array([release_cost(p,released,scene) for p in seen])
    i = np.argmin(cost)
    if cost[i]>.7 or (len(cost)>1 and np.partition(cost,1)[1]-cost[i]<.2):
        return None
    return i


def advance(paths, active, seen, t, scale):
    """One-to-one adjacent-frame associations, with short velocity lookahead."""
    following = {}
    if active and seen:
        prev = np.array([paths[i][-1][1].xy for i in active])
        dt = t-paths[active[0]][-1][0]
        pred = prev.copy()
        for row,i in enumerate(active):
            if len(paths[i]) > 1:
                t0, p0 = paths[i][-2]
                pred[row] += .55*(prev[row]-p0.xy)*min(2,dt/(t-dt-t0))
        d = cdist(pred,[p.xy for p in seen])
        gate = .48*scale + .12*dt
        rows,cols = linear_sum_assignment(np.c_[d,np.full((len(d),len(d)),gate)])
        for row,col in zip(rows,cols):
            if col < len(seen):
                following[col] = active[row]
    for j,p in enumerate(seen):
        if j not in following:
            following[j] = len(paths)
            paths.append([])
        paths[following[j]].append((t,p))
    return list(following.values())


def spin(path, scale):
    """Fit rotation from planar moments, allowing different shape symmetries."""
    times, moments = [], []
    for t,p in path:
        if abs(t-path[0][0])>5:
            break
        if p.shared or not .8*scale**2 < p.area < 1.4*scale**2:
            continue
        x,y = (p.cloud[:,:2]-p.xy).T
        z = x + 1j*y
        powers = z[:,None]**np.arange(2,7)
        moments.append(powers.sum(0)/np.maximum(1e-30,np.abs(powers).sum(0)))
        times.append(t)
    if len(times)<8:
        return None
    phase = np.unwrap(np.angle(moments),axis=0)
    dt = np.array(times)[:,None]-path[0][0]
    velocity, angle = np.linalg.lstsq(np.c_[dt,np.ones(len(times))],phase,rcond=None)[0]
    quality = np.abs(np.mean(moments*np.exp(-1j*dt*velocity),axis=0))
    return velocity,angle,quality


def rotation_cost(a,b,dt):
    if a is None or b is None:
        return 0.
    strength = np.minimum(a[2],b[2])
    k = np.argmax(strength)
    mismatch = b[1][k]-a[1][k]-.5*dt*(a[0][k]+b[0][k])
    drift = b[0][k]-a[0][k]
    return strength[k]*(1-np.cos(mismatch)+min(2,abs(drift)))


def velocity(path):
    end = [(t,p.xy) for t,p in path[:10] if abs(t-path[0][0])<=.4]
    if len(end)<2:
        return None
    times,points = zip(*end)
    dt = np.array(times)-np.mean(times)
    return dt @ np.array(points)/(dt @ dt)


def motion_cost(a,b,delta,dt,scale):
    distance = np.linalg.norm(delta)
    velocities = [v for v in (a,b) if v is not None]
    if not velocities:
        return distance/(.45*scale+.05*dt)
    # Each observed end constrains a gap, including a first live sighting
    # for which only the incoming velocity is available.
    errors = [np.linalg.norm(delta-dt*v) for v in velocities]
    # Relative travel, not wall time, sets the uncertainty. A change of
    # cadence that rescales all velocities leaves this comparison intact.
    travel = np.mean([np.linalg.norm(dt*v) for v in velocities])
    return (.25*distance+.75*np.mean(errors))/(scale+.5*travel)


def reconnect(paths, target, t, scale, final=False):
    """Join gaps jointly so a hidden distractor cannot claim a continuous track."""
    if paths[target][-1][0] == t:
        return target
    # A few isolated fragments at a camera boundary give unreliable links.
    ids = [i for i,p in enumerate(paths) if i==target or p[-1][0]==t or
           sum(not q.shared and q.area>.7*scale**2 for _,q in p)>=3]
    n = len(ids)
    heads = [spin(paths[i],scale) for i in ids]
    tails = [spin(paths[i][::-1],scale) for i in ids]
    incoming = [velocity(paths[i][::-1]) for i in ids]
    outgoing = [velocity(paths[i]) for i in ids]
    cost = np.full((n,2*n), 1e4)
    for i,src in enumerate(ids):
        end,x = paths[src][-1]
        cost[i,n+i] = 5
        for j,dst in enumerate(ids):
            start,y = paths[dst][0]
            dt = start-end
            if dt <= 0:
                continue
            dist = np.linalg.norm(x.xy-y.xy)
            a,b = incoming[i],outgoing[j]
            speed = max([.18]+[np.linalg.norm(v) for v in (a,b) if v is not None])
            if final or dist < scale+speed*dt:
                travel = motion_cost(a,b,y.xy-x.xy,dt,scale)
                cost[i,j] = travel + .3*np.log1p(dt) + rotation_cost(tails[i],heads[j],dt)
    rows,cols = linear_sum_assignment(cost)
    best = cost[rows,cols].sum()
    links = {ids[i]:ids[j] for i,j in zip(rows,cols) if j<n}
    while target in links:
        # Check the assignment margin on each gap carrying our identity.
        i,j = ids.index(target),ids.index(links[target])
        alternate = cost.copy()
        alternate[i,j] = 1e4
        margin = alternate[linear_sum_assignment(alternate)].sum() - best
        if not final and margin < .12:
            raise ValueError('Ambiguous track across occlusion')
        target = links[target]
    if paths[target][-1][0] != t:
        raise ValueError('Target not resolved in live scene')
    return target


def measured_choice(paths, candidates, release, scene, t):
    """Rank supported release-to-live paths after observation recovery."""
    scores = {}
    ranked = sorted((release_cost(p,release,scene),i) for i,p in enumerate(candidates))
    for cost,i in ranked:
        if scores and cost > min(scores.values())+.5:
            break
        try:
            end = reconnect(paths,i,t,scene.scale,final=True)
        except ValueError:
            continue
        p = paths[end][-1][1]
        # A sequence of real measurements is stronger than an isolated
        # clipped detection. A merged region can guide a view, never contact.
        cost += .2*abs(np.log(p.area/scene.area)) + .3/len(paths[end])
        scores[end] = min(cost,scores.get(end,np.inf))
    # A missed fast roll may have split the path beyond the continuity
    # gate. Rank the still-visible alternatives against the last measured
    # position. Equal scores favor a fuller patch and a shorter approach.
    # The result is a viewing target. Contact requires fresh local tracking.
    if not scores:
        start = paths[ranked[0][1]][-1][1].xy if ranked else release
        for i,path in enumerate(paths):
            if path[-1][0]==t:
                scores[i] = release_cost(path[-1][1],start,scene)
    if not scores:
        raise ValueError('No measured live surface')
    def rank(i):
        p = paths[i][-1][1]
        return (scores[i],p.shared,-len(p.cloud),np.linalg.norm(p.xy-release))
    return paths[min(scores,key=rank)][-1][1]


def remember(ctx):
    demo, live = ctx.demo_frames, ctx.current
    closed, release, opened = transfer(demo)
    floor = float(ctx.perception.estimate_support(live)['center'][2])
    scene = Scene.measure(demo[:closed],live,floor)
    release = contact_center(demo[closed:opened],release,scene)
    paths, active = [], []
    t = 0.
    last = None
    # Start on the first observation of release, even while the hand is low.
    for f in demo[opened:]:
        if last is not None:
            elapsed = f.ref.time_s - last.ref.time_s
            t += elapsed if elapsed>0 else f.control_dt
        active = advance(paths,active,scene.surfaces(f),t,scene.scale)
        last = f
    # The first sighting can be in either phase. Recompute release
    # candidates after each extension until the identity is resolved.
    retries = max(1,round(1./live.control_dt))
    for retry in range(retries+1):
        t += live.control_dt
        visible = scene.surfaces(live)
        if retry:
            # A flat slab can miss an edge-on or tipped piece. Reconsider
            # unmatched complete wrist silhouettes as additional evidence.
            for q in scene.wrist(live):
                if (not q.shared and .5*scene.area < q.area and
                        .5*scene.height < q.xyz[2]-floor < 1.5*scene.height and
                        all(np.linalg.norm(q.xy-p.xy) > .8*scene.scale for p in visible)):
                    visible.append(q)
        active = advance(paths,active,visible,t,scene.scale)
        try:
            # Once a visible surface occupies the release footprint, a
            # later unrelated trajectory cannot supersede that evidence.
            candidates = []
            resolved_at = np.inf
            for path in paths:
                onset,p = path[0]
                if onset > resolved_at:
                    break
                candidates.append(p)
                local = np.linalg.norm(p.cloud[:,:2]-release,axis=1)<.8*scene.scale
                if not p.shared and release_cost(p,release,scene)<.7 and local.mean()*p.area>.20*scene.area:
                    resolved_at = onset
            target = release_index(candidates,release,scene)
            if target is None:
                raise ValueError('No unambiguous post-release measurement')
            end = reconnect(paths,target,t,scene.scale)
            return scene, paths[end][-1][1]
        except ValueError:
            if retry==retries or live.steps_left<160:
                return scene, measured_choice(paths,candidates,release,scene,t)
            ctx.hold(1,1)
            live = ctx.current
