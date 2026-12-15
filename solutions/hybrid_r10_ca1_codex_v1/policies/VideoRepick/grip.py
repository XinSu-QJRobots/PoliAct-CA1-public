"""Vertical grasps selected on the current wrist depth cloud."""
import numpy as np


def axes(yaw):
    c,s = np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s],[s,c]])


def select(piece, obstacles, current, missed=None):
    # The closing direction is tool y. Look for two opposing contacts
    # centered across the finger pads, including inside concave outlines.
    centered = piece.cloud[:,:2]-piece.xy
    choices = []
    sparse = []
    for yaw in np.linspace(-np.pi/2,np.pi/2,60,endpoint=False):
        rot = axes(yaw)
        x,y = (centered @ rot).T
        bands = [y[np.abs(x-offset) < .003] for offset in (-.006,0,.006)]
        dense = all(len(b) >= 3 for b in bands)
        if dense:
            edges = np.array([[np.min(b),np.max(b)] for b in bands])
            lo,hi = edges[:,0].min(),edges[:,1].max()
        else:
            # Sparse views can resolve the outline but no pad-width bands.
            # Minimize the enclosing jaw span over the measured outline.
            lo,hi = y.min(),y.max()
        width = hi-lo
        if width > .070 or width < .006:
            continue
        offset = (hi+lo)/2
        xy = piece.xy + rot[:,1]*offset
        # Penalize contact at only one corner, and prefer a short grasp
        # span with room for both fingers to descend beside the object.
        cost = np.abs(edges[0]-edges[2]).sum() + .20*width if dense else width
        cost += .001*abs(yaw-current)
        if missed is not None:
            cost += .010*abs(np.cos(yaw-missed))**12
        for center,radius in obstacles:
            u,v = abs((center-xy) @ rot)
            gap = np.hypot(max(0,u-.011),max(0,v-.059)) - radius
            cost += max(0,.005-gap)*5
        (choices if dense else sparse).append((cost,yaw,xy))
    if not choices:
        choices = sparse
    if not choices:
        return None
    _,yaw,xy = min(choices,key=lambda x:x[0])
    return xy,float(yaw)
