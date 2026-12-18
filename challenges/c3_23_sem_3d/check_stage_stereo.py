"""The test of check_stage.py for the matching of S3-b and S3-c: random errors are added to the stage position of every view before the matching.

    python check_stage_stereo.py S3-c_13_A          # recorded before with acquire3d.py"""
import sys

import numpy as np
from acquire3d import REFERENCES
from kit import OUT
from mlm3.sem.score import score_s3
from score_rounds import Saved
from stereo import fuse, match, search_range, write_ply

name = sys.argv[1]
d = dict(np.load(OUT / f"{name}.npz"))
n, task = len(d["stage"]), str(d["task"])
for nm in (0, 10, 20, 50, 100):
    for draw in range(2 if nm else 1):
        error = np.zeros((n, 4))
        error[:, :2] = np.random.default_rng(draw).normal(0, nm * 1e-6, (n, 2))         # mm
        e = {**d, "stage": d["stage"] + error}
        f = OUT / f"{name}_stage.ply"
        write_ply(f, fuse(e, {i: match(e, i, search_range(task, float(d["z_um"]))) for i in REFERENCES}))
        print("%s, stage error %3d nm, draw %d: F %.2f" % (name, nm, draw, score_s3(Saved(d, n), f)["f_score"]), flush=True)
