"""Step 1 of the workflow: which aromatic core? Every simulated measurement (side group unknown)
is scored against the bare cores (R = H) of the library."""
import json
from multiprocessing import Pool

import numpy as np

import library as L
import match

CORES = list(L.CORES_CAL) + list(L.CORES_TEST)


def one(job):
    core, i = job
    d = np.load(f"sims/meas_{core}.npz")
    s = [match.score(d["meas"][i], d["dz"][i], np.load(f"sims/cand_{c}.npz")["H"])[0] for c in CORES]
    return dict(core=core, group=str(d["truth"][i]), scores=s)


if __name__ == "__main__":
    jobs = [(c, i) for c in CORES for i in range(0, 2 * len(L.GROUPS), 2)]     # one measurement per molecule
    with Pool(4) as pool:
        rows = pool.map(one, jobs)
    ok = np.array([CORES[int(np.argmax(r["scores"]))] == r["core"] for r in rows])
    wrong = [(r["core"], r["group"], CORES[int(np.argmax(r["scores"]))]) for r in rows if CORES[int(np.argmax(r["scores"]))] != r["core"]]
    json.dump(dict(cores=CORES, n=len(rows), top1=float(ok.mean()), wrong=wrong, rows=rows), open("results_core.json", "w"), indent=1)
    print("core top-1", ok.mean(), "of", len(rows), "chance", 1 / len(CORES)); print("wrong:", wrong)
