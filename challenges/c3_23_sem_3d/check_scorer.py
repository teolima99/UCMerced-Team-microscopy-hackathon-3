"""Does the scorer's search for the best shift find it? The same search (copied from score_s3) is started from the middle heights, as the scorer
does, and from zero; on our model, and on the true surface without its deepest 30 %, which is right by construction.

    python check_scorer.py S3-c_206_A [...]"""
import sys

import numpy as np
from kit import OUT
from mlm3.sem.score import S3_TASKS, s3_truth
from scipy.spatial import cKDTree
from score_rounds import Saved
from sem_twin import scene3d


def f_score(gt, rec, tau, half, z):
    """F after the search started at height shift z (um), and the shift where the search stops."""
    tree, shift = cKDTree(gt), np.array([0.0, 0.0, z])
    for _ in range(25):
        r = rec + shift
        r = r[(np.abs(r[:, :2]) <= half * 1.2).all(1)]
        d, i = tree.query(r, distance_upper_bound=max(10 * tau, 0.05 * half))
        ok = np.isfinite(d)
        step = np.median(gt[i[ok]] - r[ok], axis=0)
        shift = shift + step
        if np.linalg.norm(step) < 0.05 * tau:
            break
    r = rec + shift
    r = r[(np.abs(r[:, :2]) <= half).all(1)]
    p, q = (tree.query(r)[0] < tau).mean(), (cKDTree(r).query(gt)[0] < tau).mean()
    return 2 * p * q / (p + q), shift


for name in sys.argv[1:]:
    d = np.load(OUT / f"{name}.npz")
    s = Saved(d, len(d["images"]))
    T = S3_TASKS[s.task]
    gt = s3_truth(s, s.task)[0]
    V, F = scene3d.load_mesh(OUT / f"{name}_model.ply")
    for what, P in (("our model", scene3d.sample_surface(np.asarray(V, float), F, 200_000)), ("truth without its deepest 30 %", gt[gt[:, 2] > np.quantile(gt[:, 2], 0.3)])):
        for start, z in (("middle heights", np.median(gt[:, 2]) - np.median(P[:, 2])), ("zero", 0.0)):
            f, shift = f_score(gt, P, T["tau_nm"] * 1e-3, T["roi_um"] / 2, float(z))
            print("%s, %s, search from %s: F %.2f, stops at height shift %.2f um" % (name, what, start, f, shift[2]), flush=True)
