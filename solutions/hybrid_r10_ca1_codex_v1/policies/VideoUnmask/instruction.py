"""Ordered color groups, with quantity and spatial restrictions."""
from dataclasses import dataclass
import re

import numpy as np
from scipy.optimize import linear_sum_assignment
from poliact.perception.geometry import project

from .memory import COLORS, labels_for

NAMES = dict(zip(COLORS, COLORS))
NAMES.update(scarlet='red', crimson='red', emerald='green', lime='green', azure='blue',
             cobalt='blue', grey='gray', violet='purple', turquoise='cyan', gold='yellow')
ORDINAL = dict(first=1, second=2, third=3, fourth=4, fifth=5)
NUMBER = dict(one=1, two=2, both=2, three=3, four=4, five=5)


@dataclass(frozen=True)
class Request:
    color: str
    side: str
    rank: int
    count: int | None
    minimum: int


def parse(goal):
    words = re.findall(r'[a-z]+|\d+|[,.]', goal.lower().replace("don't", 'do not'))
    mentions = [i for i, w in enumerate(words) if w in NAMES]
    result = []
    last = -1
    for i, end in zip(mentions, mentions[1:]+[len(words)]):
        prefix = words[last+1:i]
        last = i
        if any(w in prefix for w in ('except', 'ignore', 'skip', 'excluding', 'not', 'avoid')):
            continue
        tail = words[i+1:end]
        stop = next((j for j,w in enumerate(tail) if w in (',', '.', 'and', 'then', 'after', 'before', 'followed')), len(tail))
        start = max((j+1 for j,w in enumerate(prefix) if w in (',', '.', 'and', 'then', 'followed', 'by', 'after', 'before')), default=0)
        context = prefix[start:] + tail[:stop]
        side = next((w.removesuffix('most') for w in context if w.removesuffix('most') in
                     ('left', 'right', 'front', 'back', 'nearest', 'farthest', 'middle', 'center')), '')
        rank = next((ORDINAL[w] for w in context if w in ORDINAL), 1) if side else 1
        # In "both the red cube and the blue cube" both scopes over
        # coordinated mentions. In "both red cubes" it counts sites.
        coordinated = 'and' in tail and end < len(words) and not any(
            w in tail[:stop] for w in ('cubes', 'blocks', 'ones', 'containers', 'covers'))
        if coordinated and 'both' in context:
            context = [w for w in context if w != 'both']
        plural = any(w in context for w in ('all', 'every', 'each', 'cubes', 'blocks', 'containers', 'covers'))
        count = next((NUMBER[w] if w in NUMBER else int(w) for w in context if w in NUMBER or w.isdigit()), None)
        if count is None and (side or not plural):
            count = 1
        needed = count or (2 if 'cubes' in context or 'blocks' in context else 1)
        req = Request(NAMES[words[i]], side, rank, count, needed + rank - 1)
        # In "A after B" the second mention is performed first.
        if result and 'after' in prefix and ',' not in prefix:
            result.insert(-1, req)
        else:
            result.append(req)
    return result


def constrained_labels(scores, requests, reachable=None, completed=(), exhausted=False):
    """Maximum posterior assignment after the independent survey retry.

    The instruction supplies lower bounds on the number of distinct sites of
    each color. Unknown mass penalizes weak sightings in the cost, while a
    brief but unique observation can still support a required role.
    """
    unknown = np.maximum(0., 1. - scores.sum(axis=1))
    peak = np.maximum(scores.max(axis=1), unknown)
    labels = [COLORS[row.argmax()] if row.max() > u else None for row,u in zip(scores, unknown)]
    # Finished sites never become candidates or references in a later solve.
    used = {k for _,k in completed}
    free = [k for k in range(len(scores)) if k not in used]
    roles, flexible = [], []
    for j, name in enumerate(COLORS):
        consumed = required = 0
        spatial = False
        for i,req in enumerate(requests):
            if req.color != name or (completed and i < completed[-1][0]):
                continue
            done = sum(group == i for group,_ in completed)
            remaining = req.minimum - req.rank + 1 - done
            if remaining > 0:
                required = max(required, consumed + remaining + req.rank - 1)
                consumed += remaining
                spatial |= bool(req.side) or req.count is None
        count = min(len(free), required)
        roles.extend([j] * count)
        flexible.extend([not spatial] * count)
    if not roles:
        return labels
    # Marginalize missing color evidence with a symmetric prior. This permits
    # elimination (a hidden cube is more likely red than a clearly blue one).
    # All columns still correspond to independently observed physical covers.
    posterior = scores + unknown[:, None] / len(COLORS)
    baseline = np.maximum(peak, posterior.max(axis=1))
    loss = np.log(baseline) - np.log(np.maximum(posterior[:, roles].T, np.finfo(float).tiny))
    loss = loss[:, free]
    if reachable is not None:
        # A blocked red cover still counts when ranking red sites from the
        # left. Access affects only interchangeable action choices.
        blocked = ~np.asarray(reachable, dtype=bool)[free]
        loss[np.ix_(flexible, blocked)] += 1 + loss.max()
    # Missing evidence can support elimination. A measured majority for a
    # different color with below-chance support for this one contradicts it.
    # Prefer another viewpoint over relabeling that distractor for access.
    contrary = ((scores[free].max(axis=1) > .5) &
                (posterior[free][:, roles].T < 1 / len(COLORS)))
    unmatched = (loss.max() + 1) * (len(roles) + 1)
    # A conflict prompts an additional view, never a permanent veto. Once
    # views are exhausted, compare relative evidence over all measured sites.
    cost = loss if exhausted else np.hstack([
        np.where(contrary, 2*unmatched, loss), np.full((len(roles), len(roles)), unmatched)])
    rows, cols = linear_sum_assignment(cost)
    for i,k in zip(rows, cols):
        if k < len(free):
            labels[free[k]] = COLORS[roles[i]]
    return labels


def schedule(ob, requests, sites, scores, *, final=False, reachable=None, completed=(),
             deferred=(), exhausted=False):
    """Return ordered (request, site) pairs. A missing site requests another view."""
    if not requests:
        return None
    if not sites:
        return [(0, None)] if final else None
    labels = constrained_labels(scores, requests, reachable, completed, exhausted) if final else labels_for(scores, .56)
    points = np.array([[*b.xy, b.z] for b in sites])
    uv, depth = project(ob.cameras['front'], points)
    x = uv[:, 0]
    axes = dict(left=x, right=-x, front=depth, nearest=depth, back=-depth, farthest=-depth)
    pending = []
    indices = [k for _,k in completed]
    for i,req in enumerate(requests):
        if completed and i < completed[-1][0]:
            continue
        done = sum(group == i for group,_ in completed)
        count = None if req.count is None else req.count - done
        if count == 0:
            continue
        pool = [k for k,c in enumerate(labels) if c == req.color and k not in indices]
        if not pool and done and count is None and (done >= req.minimum or exhausted):
            continue
        if not pool or (len(pool) < req.minimum - done and not final):
            return pending + [(i, None)] if final else None
        start = sites[indices[-1]].xy if indices else ob.tcp[:2]
        if req.side:
            axis = (abs(x-np.median(x[pool])) if req.side in ('middle', 'center')
                    else axes[req.side])
            pool.sort(key=lambda k: axis[k])
            pool = pool[req.rank-1:]
        elif count and count < len(pool):
            confidence = scores[:, COLORS.index(req.color)]
            pool.sort(key=lambda k: (reachable is not None and not reachable[k],
                                     -confidence[k], np.linalg.norm(sites[k].xy-start)))
            if not final and confidence[pool[count-1]] - confidence[pool[count]] < .15:
                return None
        else:
            pool.sort(key=lambda k: (reachable is not None and not reachable[k],
                                     np.linalg.norm(sites[k].xy-start)))
        if deferred and not req.side:
            # A miss changes preference between legal alternatives only.
            pool.sort(key=lambda k: k in deferred)
        indices.extend(pool[:count])
        pending.extend((i,k) for k in pool[:count])
        short_plural = count is None and done + len(pool) < req.minimum and not exhausted
        if not pool or (count and len(pool) < count) or short_plural:
            # Preserve the executable prefix. Its approach may expose the
            # missing site, but a later group cannot bypass this one.
            return pending + [(i, None)] if final else None
    return pending
