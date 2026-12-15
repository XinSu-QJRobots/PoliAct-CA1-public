"""Decode the request and find releases of the specified cube."""
import re

import numpy as np
from poliact.perception.color import color_mask
from poliact.perception.geometry import backproject


_ORDINALS = 'first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth'.split()
_NUMBERS = 'one two three four five six seven eight nine ten eleven twelve'.split()
_COLORS = {'red', 'green', 'blue', 'orange', 'yellow', 'cyan', 'purple'}


def instruction(text):
    exclusion = r'\b(?:not|except(?: for)?|excluding|ignore|rather than|instead of|as opposed to)\s+(?:the\s+)?(?:second[- ]to[- ]last|\w+)'
    text = re.sub(exclusion, '', text.lower())
    words = re.findall(r'[a-z]+|\d+(?:st|nd|rd|th)?', text)
    colors = _COLORS.intersection(words)
    if len(colors) != 1:
        return None
    # Distinguish explicit ordinals and numbered targets from sequence sizes.
    ranks = set()
    for i, word in enumerate(words):
        if word in _ORDINALS:
            ranks.add(1 + _ORDINALS.index(word))
        elif re.fullmatch(r'\d+(?:st|nd|rd|th)', word):
            ranks.add(int(word[:-2]))
        elif i and words[i-1] in ('number', 'target', 'ring', 'position', 'spot', 'placement'):
            if word.isdigit():
                ranks.add(int(word))
            elif word in _NUMBERS:
                ranks.add(1 + _NUMBERS.index(word))
    if len(ranks) > 1 or 0 in ranks:
        return None
    rank = next(iter(ranks), 1)
    # Limit relative ordinals to references to a placement, leaving later
    # instructions such as 'before the final retreat' out of the rank.
    relative = re.search(r'\b(last|final|latest|penultimate)\b(?!\s+(?:retreat|step|lift|withdrawal|action|move|button|press))', text)
    if relative:
        if relative.group() == 'penultimate':
            return colors.pop(), -2
        preceding = re.search(r'\b(?:before|preceding)\s+(?:the\s+)?$', text[:relative.start()])
        if not ranks or preceding or re.search(r'(?:to|from)\W+(?:the\s+)?$', text[:relative.start()]):
            return colors.pop(), -rank - int(bool(preceding))
    if ranks:
        return colors.pop(), rank - 1
    return None


def carrying(frame, color, size, *, check_surface=False):
    for view in ('wrist', 'front'):
        cam = frame.cameras.get(view)
        if cam is None:
            continue
        xyz, uv = backproject(cam, stride=2)
        near = np.linalg.norm(xyz - frame.tcp[:3], axis=1) < .8 * size
        if near.sum() < 6:
            continue
        u, v = uv[near].T
        if color_mask(cam.rgb[v, u], color, min_saturation=.25).mean() > .2:
            return True
        if check_surface:
            # While the jaws maintain the measured grasp width, a shadow can
            # suppress colour. Look for a raised face between the fingers.
            delta = (xyz[near] - frame.tcp[:3]) / size
            inside = np.linalg.norm(delta[:, :2], axis=1) < .33
            if np.count_nonzero(inside & (abs(delta[:, 2] - .5) < .2)) >= 6:
                return True
    return False


def releases(frames, color, table):
    # Detect departures from the open-jaw plateau, not a prescribed grasp
    # width. Confirm each carry by colour in the measured TCP neighbourhood.
    widths = np.array([np.sum(f.fingers_m) for f in frames])
    opened = np.percentile(widths, 98)
    noise = np.median(abs(np.diff(widths))) if len(widths) > 1 else 0
    closed = widths < opened - max(.025 * opened, 5 * noise)
    changes = np.diff(np.r_[False, closed, False].astype(int))
    events = []
    for start, stop in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        if stop == len(frames):
            continue
        width = np.median(widths[start:stop])
        if width < .05 * opened:
            continue
        release = frames[stop - 1].tcp[:3]
        if release[2] - table > 1.5 * width:
            continue
        # Confirm the carry at separated instants. Continue into adjacent
        # frames when shadow or an occluder hides the first observations.
        samples = np.unique(np.linspace(start, stop - 1, min(13, stop-start)).round().astype(int))
        visible = 0
        for i in sorted(samples, key=lambda k: -frames[k].tcp[2]):
            if carrying(frames[i], color, width):
                visible += 1
                if visible >= min(2, len(samples)):
                    events.append((int(stop - 1), release[:2]))
                    break
    return events
