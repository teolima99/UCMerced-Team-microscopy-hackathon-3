"""Where a point of the specimen appears in each view of the tilt series, from the stage read-backs."""
import math

import numpy as np


def cameras(stage, pivot, roi, angle_deg, px, shape):
    """Per view: M (2 x 3) and c (2): column, row = M p + c; and the unit vector towards the gun, in the region frame."""
    H, W = shape
    M, C, D = [], [], []
    ph = math.radians(angle_deg)
    for x, y, tilt, rot in stage:
        a, t = math.radians(-rot), math.radians(tilt)
        R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        T = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
        Q = T @ R                                               # chamber = Q (p + roi); third row: height towards the gun
        S = np.array([[math.cos(ph), math.sin(ph)], [math.sin(ph), -math.cos(ph)]]) / px
        off = Q[:2] @ np.array([roi[0], roi[1], 0.0]) - np.array([x - pivot[0], y - pivot[1]]) * 1e3
        M.append(S @ Q[:2])
        C.append(S @ off + np.array([W / 2 - 0.5, H / 2 - 0.5]))
        D.append(Q[2])
    return np.array(M), np.array(C), np.array(D)
