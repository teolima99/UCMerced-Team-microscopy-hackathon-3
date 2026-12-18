"""Score the models of stereo.py with the kit's score_s3, next to two simple models, and append the results to scores3d.jsonl.

    python score3d.py S3-b_101 [S3-c_201_A ...]

flat: the bare ground. one_direction: the matching of the first direction only (5 views), without the vote. The time counts the recording only."""
import json
import sys

import numpy as np
from kit import OUT
from mlm3.sem.score import S3_TASKS, s3_truth, score_s3
from scipy.spatial import cKDTree
from score_rounds import Saved
from sem_twin import scene3d
from stereo import write_ply


def unshifted(P, s):
    """F of the model where it stands, without the shift that the scorer looks for first (a check, not the score)."""
    half, tau, T = S3_TASKS[s.task]["roi_um"] / 2, S3_TASKS[s.task]["tau_nm"] * 1e-3, s3_truth(s, s.task)[0]
    Q = P[(np.abs(P[:, :2]) <= half).all(1)]
    Q = Q[np.random.default_rng(0).choice(len(Q), min(len(Q), 200_000), replace=False)]
    p, q = (cKDTree(T).query(Q)[0] < tau).mean(), (cKDTree(Q).query(T)[0] < tau).mean()
    return float(2 * p * q / max(p + q, 1e-9))


for name in sys.argv[1:]:
    d, maps = np.load(OUT / f"{name}.npz"), np.load(OUT / f"{name}_maps.npz")
    half = S3_TASKS[str(d["task"])]["roi_um"] / 2
    g = np.arange(-half, half, 0.05)
    write_ply(OUT / f"{name}_flat.ply", np.stack([*map(np.ravel, np.meshgrid(g, g)), np.zeros(len(g) ** 2)], -1))
    write_ply(OUT / f"{name}_one_direction.ply", maps["X"][0][maps["q"][0] > 0.5])
    for model, views in (("flat", 1), ("one_direction", 5), ("model", len(d["images"]))):
        f, s = OUT / f"{name}_{model}.ply", Saved(d, views)
        r = score_s3(s, f)
        r.update(seed=s.seed, model=model, f_without_shift=unshifted(np.asarray(scene3d.load_mesh(f)[0], float), s))
        print(name, "%-13s" % model, " ".join("%s %.3f" % (k, r[k]) for k in ("score", "f_score", "precision", "recall", "time_s", "f_without_shift")), flush=True)
        with open(OUT / "scores3d.jsonl", "a") as fh:
            fh.write(json.dumps(r) + "\n")
