"""How exactly must the stage position of every view be known? Random errors are added to it before the model of S3-a is built.

    python check_stage.py S3-a_3_A"""
import sys

import numpy as np
from kit import OUT
from mlm3.sem.score import score_s3
from rounds import SETUP, Views, find, mesh, write_mesh
from score_rounds import Saved

name = sys.argv[1]
d = dict(np.load(OUT / f"{name}.npz"))
n = len(d["stage"])
for nm, draw in [(0, 0)] + [(nm, draw) for nm in (5, 10, 20) for draw in range(3)]:
    error = np.zeros((n, 4))
    error[:, :2] = np.random.default_rng(draw).normal(0, nm * 1e-6, (n, 2))             # mm
    V = Views({**d, "stage": d["stage"] + error})
    S = find(V, SETUP[V.task], verbose=False)
    f = OUT / f"{name}_stage.ply"
    write_mesh(f, *mesh(S, V.half, V.px * 4))
    print("stage error %2d nm, draw %d: %d spheres, F %.2f" % (nm, draw, len(S), score_s3(Saved(d, n), f)["f_score"]), flush=True)
