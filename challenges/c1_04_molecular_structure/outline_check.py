"""Control for meteorite.py: when the true molecule is in the list and the rings are visible, how much better than its own blurred outline does it score?
One simulated series per molecule of the 8 test cores (R = H, OH, Br), true candidate only. Prints the gain and writes results_outline.json."""
import json
import sys
from multiprocessing import Pool

import numpy as np
from scipy import ndimage as ndi

import library as L
import match


def one(job):
    core, g = job
    d = np.load(f"sims/meas_{core}.npz"); i = list(d["truth"]).index(g); c = np.load(f"sims/cand_{core}.npz")["H"]
    return dict(core=core, group=g, score=match.score(d["meas"][i], d["dz"][i], c)[0], outline=match.score(d["meas"][i], d["dz"][i], ndi.gaussian_filter(c, (0, 7.5, 7.5)))[0])


if __name__ == "__main__":
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        rows = pool.map(one, [(c, g) for c in L.CORES_TEST for g in ("H", "OH", "Br")])
    json.dump(rows, open("results_outline.json", "w"), indent=1)
    gain = np.array([r["score"] - r["outline"] for r in rows])
    print("simulated, true core: score", np.round(np.percentile([r["score"] for r in rows], [0, 50, 100]), 3), "outline", np.round(np.percentile([r["outline"] for r in rows], [0, 50, 100]), 3), "gain min/median/max", np.round(np.percentile(gain, [0, 50, 100]), 3), "positive in", (gain > 0).sum(), "of", len(gain))
    m = json.load(open("results_meteorite.json"))["molecules"]
    for r in m: print(r["name"], "gain", round(r["score"] - r["outline_only"], 3))
