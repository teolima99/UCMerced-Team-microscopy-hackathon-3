"""Score the models of rounds.py with the kit's score_s3, next to the simple rivals, and append the results to scores3d.jsonl.

    python score_rounds.py S3-a_101 [S3-a_101_A ...]

flat: the bare ground. one_view: the same program with the first image only (tilt 0), every sphere resting on the ground.
smooth (S3-d): all views, but without the small spheres."""
import json
import sys

import numpy as np
from kit import OUT
from mlm3.sem.score import S3_TASKS, score_s3


class Saved:
    """What score_s3 asks of a kit session: which sample, which region, how much instrument time."""

    def __init__(self, d, views):
        self.task, self.seed, self.backend, self.twin = str(d["task"]), int(d["seed"]), str(d["backend"]), None
        self.specimen, self.roi_um = S3_TASKS[self.task]["specimen"], tuple(d["roi_um"])
        self.clock_s = float(d["clocks"][views - 1])


if __name__ == "__main__":
    for name in sys.argv[1:]:
        d = np.load(OUT / f"{name}.npz")
        n = len(d["images"])
        for model, views in (("flat", 1), ("one_view", 1), ("smooth", n), ("model", n)):
            f = OUT / f"{name}_{model}.ply"
            if f.exists():
                r = score_s3(Saved(d, views), f)
                r.update(seed=int(d["seed"]), model=model, backend=str(d["backend"]))
                print(name, "%-8s" % model, " ".join("%s %.3f" % (k, r[k]) for k in ("score", "f_score", "precision", "recall", "chamfer_nm", "time_s")),
                      "shift nm", np.round(1e3 * np.array(r["offset_um"]), 1), flush=True)
                with open(OUT / "scores3d.jsonl", "a") as fh:
                    fh.write(json.dumps(r) + "\n")
