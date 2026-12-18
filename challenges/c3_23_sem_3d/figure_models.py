"""models.png: one row per sample: an image of the series, the true surface and our model from above, and the error of the model.

    python figure_models.py S3-a_201_A S3-d_201_A S3-c_301_A S3-b_301_A"""
import sys

import matplotlib
import numpy as np
from kit import OUT
from mlm3.sem.score import S3_TASKS, s3_truth
from scipy.spatial import cKDTree
from sem_twin import scene3d

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAMES = {"S3-a": "silica spheres", "S3-b": "cubes", "S3-c": "fracture surface", "S3-d": "pollen-like particles"}


class Sample:
    twin = None

    def __init__(self, d):
        self.task, self.seed, self.roi_um = str(d["task"]), int(d["seed"]), tuple(d["roi_um"])
        self.specimen = S3_TASKS[self.task]["specimen"]


def top(P, v, half, n=180):
    """Seen from above: in every cell the value of the highest point."""
    m, o = np.full((n, n), np.nan), np.argsort(P[:, 2])
    i, j = (np.clip((P[o, k] + half) / (2 * half) * n, 0, n - 1).astype(int) for k in (1, 0))
    m[i, j] = v[o]
    return m


fig, ax = plt.subplots(len(sys.argv) - 1, 4, figsize=(17, 4.3 * (len(sys.argv) - 1)), constrained_layout=True, squeeze=False)
for a, name in zip(ax, sys.argv[1:]):
    d = np.load(OUT / f"{name}.npz")
    s = Sample(d)
    half, tau = S3_TASKS[s.task]["roi_um"] / 2, S3_TASKS[s.task]["tau_nm"]
    truth = s3_truth(s, s.task)[0]
    V, F = scene3d.load_mesh(OUT / f"{name}_model.ply")
    model = scene3d.sample_surface(np.asarray(V, float), F, 800_000)
    model = model[(np.abs(model[:, :2]) < half).all(1)]
    error = cKDTree(truth).query(model)[0] * 1e3
    box = dict(origin="lower", extent=(-half, half, -half, half))
    lim = dict(vmin=np.percentile(truth[:, 2], 0.5), vmax=np.percentile(truth[:, 2], 99.9), cmap="viridis", **box)
    a[0].imshow(d["images"][2], cmap="gray")
    a[0].set_title("%s, %s:\none of %d images" % (s.task, NAMES.get(s.task, ""), len(d["images"])))
    a[0].axis("off")
    a[1].imshow(top(truth, truth[:, 2], half), **lim)
    a[1].set_title("true surface, from above")
    fig.colorbar(a[2].imshow(top(model, model[:, 2], half), **lim), ax=a[1:3], label="height (um)")
    a[2].set_title("our model (grey: nothing)")
    fig.colorbar(a[3].imshow(top(model, error, half), vmin=0, vmax=3 * tau, cmap="magma", **box), ax=a[3], label="distance to the true surface (nm)")
    a[3].set_title("error of the model (tolerance: %.0f nm)" % tau)
    for q in a[1:]:
        q.set_facecolor("0.75")
        q.set_xlabel("x (um)")
    a[1].set_ylabel("y (um)")
fig.savefig("models.png", dpi=75)
