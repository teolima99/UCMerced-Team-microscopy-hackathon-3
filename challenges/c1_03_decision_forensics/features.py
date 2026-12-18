"""Candidate features. All patch features are z-scored inside each 20-candidate set (the choice only compares candidates of one step)."""
import numpy as np
from scipy import ndimage

PATCH_FEATS = ["level", "rough", "grad", "curv"]
HIST_FEATS = ["d_prev", "d_min", "novelty", "sim_best"]
POS_FEATS = ["list_idx", "img_x", "img_y", "img_r"]
ALL = PATCH_FEATS + HIST_FEATS + POS_FEATS

def patch_stats(p):
    p = p.astype(np.float64)
    gy, gx = np.gradient(p)
    lap = ndimage.laplace(p)
    return [p.mean(), p.std(), np.hypot(gx, gy).mean(), np.abs(lap).mean()]

def z(a):
    s = a.std(axis=0, keepdims=True)
    return (a - a.mean(axis=0, keepdims=True)) / np.where(s < 1e-12, 1, s)

def step_features(P, xy, picks_p, picks_xy):
    """Raw features [20,F] of one step. P [20,20,20] patches, xy [20,2] centres; picks_* are the earlier picks only."""
    F = np.zeros((20, len(ALL)))
    F[:, :4] = [patch_stats(p) for p in P]
    flat = P.reshape(20, -1)
    if picks_p:
        pp = np.array(picks_p).reshape(len(picks_p), -1)
        F[:, 4] = np.linalg.norm(xy - picks_xy[-1], axis=1)
        F[:, 5] = np.min([np.linalg.norm(xy - q, axis=1) for q in picks_xy], axis=0)
        F[:, 6] = np.min(np.linalg.norm(flat[:, None] - pp[None], axis=2), axis=1)
        best = pp[int(np.argmax(pp.mean(1)))]          # highest-level earlier pick = "best so far"
        F[:, 7] = -np.linalg.norm(flat - best, axis=1)
    F[:, 8] = np.arange(20)
    F[:, 9], F[:, 10] = xy[:, 0], xy[:, 1]
    F[:, 11] = np.hypot(xy[:, 0] - 128, xy[:, 1] - 128)
    return z(F)

def build(trace, cpos):
    """Z [n,20,F] and y [n]. History features use only picks made BEFORE each step."""
    n = len(trace)
    y = np.array([trace[i]["selected_candidate"] for i in range(n)])
    X = np.zeros((n, 20, len(ALL))); pp, pxy = [], []
    for i in range(n):
        P = np.array(trace[i]["patches"], dtype=np.float64); xy = cpos[i].astype(float)
        X[i] = step_features(P, xy, pp, pxy)
        pp.append(P[y[i]]); pxy.append(xy[y[i]])
    return X, y
