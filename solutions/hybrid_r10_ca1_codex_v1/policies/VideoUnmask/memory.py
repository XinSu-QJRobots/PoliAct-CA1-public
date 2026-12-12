"""Cross-view evidence for the cube that occupied each static site."""
import cv2
import numpy as np
from scipy.spatial import cKDTree

from .vision import cloud


COLORS = ('red', 'orange', 'yellow', 'green', 'cyan', 'blue', 'purple',
          'black', 'gray', 'white')
HUES = np.array([0., 30., 60., 120., 180., 240., 285.])


def color_likelihoods(rgb, reference):
    """Soft circular hue votes, fading into exposure-relative gray levels."""
    h, s, v = cv2.cvtColor(rgb.astype(np.float32)[None] / 255, cv2.COLOR_RGB2HSV)[0].T
    # Circular interpolation gives evidence only to adjacent hues. A pure
    # blue observation cannot become spurious red evidence in a sparse scene.
    anchors = np.r_[HUES, 360.]
    lo = np.searchsorted(anchors, h, side='right').clip(1, len(HUES)) - 1
    frac = (h-anchors[lo]) / (anchors[lo+1]-anchors[lo])
    hues = np.zeros((len(h), len(HUES)))
    pixel = np.arange(len(h))
    hues[pixel, lo] = 1-frac
    hues[pixel, (lo+1) % len(HUES)] = frac
    chroma = np.clip((s-.14)/.25, 0, 1) * np.clip(v/.15, 0, 1)
    light = v * 255 / max(reference, 1.)
    black = np.clip((.85-light)/.35, 0, 1)
    white = np.clip((light-1.28)/.4, 0, 1)
    gray = np.stack([black, 1-black-white, white], axis=1)
    return np.hstack([hues * chroma[:, None], gray * (1-chroma[:, None])])


def recall(demo, sites, support):
    """Use both views throughout the video, before any execution lifts.

    The cube lies under the boss inside the stepped shell. Backproject into
    disjoint columns below the measured shoulders, so a cropped side counts
    and projected patterns on the table or cover cannot vote as cubes.
    """
    evidence = np.zeros((len(sites), len(COLORS)))
    if not sites:
        return evidence
    tree = cKDTree([b.xy for b in sites])
    radius = np.array([.63*b.width for b in sites])
    tops = np.array([b.z for b in sites])
    ceiling = np.array([(b.shoulder if b.shoulder is not None else b.z-.009) - .005 for b in sites])
    for ob in demo:
        for cam in ob.cameras.values():
            p, uv = cloud(cam)
            # Estimate occlusion separately for this frame and view. A different
            # camera or later reveal is independent evidence even after a cover.
            high = p[(p[:, 2] > tops.min()-.005) & (p[:, 2] < tops.max()+.005)]
            dist, k = tree.query(high[:, :2])
            cap = (dist < radius[k]) & (np.abs(high[:, 2]-tops[k]) < .005)
            cap_pixels = np.bincount(k[cap], minlength=len(sites))
            # The support also supplies a robust exposure reference in this view.
            on_table = np.abs(p[::64, 2]-support) < .003
            valid = (p[:, 2] > support + .005) & (p[:, 2] < ceiling.max())
            d, idx = tree.query(p[valid, :2])
            mask = (d < radius[idx]) & (p[valid, 2] < ceiling[idx])
            if not mask.any():
                continue
            x, y = uv[::64][on_table].T
            reference = np.median(cam.rgb[y, x].mean(axis=1)) if len(x) else 127.5
            u, v = uv[valid][mask].T
            votes = color_likelihoods(cam.rgb[v, u], reference)
            # Weight points near the measured centre more than boundary pixels
            # where depth noise can mix a hood side into the cube column.
            relative = d[mask] / radius[idx[mask]]
            votes *= np.exp(-2 * relative[:, None]**2)
            frame = np.zeros_like(evidence)
            np.add.at(frame, idx[mask], votes)
            # Diminishing returns on pixel count let both viewpoints contribute.
            pixels = frame.sum(axis=1)
            weight = np.sqrt(pixels) / np.maximum(1, pixels + cap_pixels)
            evidence += frame * weight[:, None]
    return evidence / (1 + evidence.sum(axis=1, keepdims=True))


def labels_for(scores, minimum):
    result = []
    for row in scores:
        a, b = np.argsort(row)[-2:]
        result.append(COLORS[b] if row[b] > minimum and row[b]-row[a] > .15 else None)
    return result
