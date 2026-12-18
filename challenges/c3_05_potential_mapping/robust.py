"""Would another inference change the verdict on the policies? Same 40 test surfaces, one noise seed, 16.5 s. Nothing is tuned here.

The reconstruction assumes 0.28 Hz of error per point, while the corrected reading is off by about 0.1 Hz: too much caution could hide
a real difference between policies. Repeated with 0.10 Hz, with 6 and 9 lateral functions per axis. Also the trivial answers:
a flat total energy at every height (true mean), and no apex energy at all.
"""
import json
from multiprocessing import Pool

import numpy as np

from surfaces import HERE, Surface
from analyse import METRICS, ratio, table
from benchmark_time import HEIGHTS, surface_job
from policies import NOISE
from reconstruct import grid

if __name__ == "__main__":
    f = json.loads((HERE / "settings.json").read_text())["focused"]
    noise = dict(NOISE, model_sigma=.10)
    cfg = []
    for c in (6, 9):
        for q in ("spacefill", "adaptive", "noncurrent", "ordered", "planned"):
            cfg.append(dict(name=q, policy=q, centers=c, times=(16.5,), noise=noise))
        cfg.append(dict(name="focused chosen", policy="focused", centers=c, times=(16.5,), noise=noise, **f))
    ids = [(fam, i) for i in range(100, 120) for fam in ("exp", "morse")]
    with Pool(4) as pool:
        rows = sum(pool.imap_unordered(surface_job, [(fam, i, (0,), cfg) for fam, i in ids]), [])
    for c in (6, 9):
        print(f"\nassumed error 0.10 Hz, {c} functions per axis: geometric mean, ratio to spacefill [95 %]")
        for q in table(rows, "df", 16.5, c):
            print(f"  {q:15s}", " | ".join("{} {:.2f}: {:.2f} [{:.2f}, {:.2f}]".format(m, np.exp(np.log(table(rows, m, 16.5, c)[q]).mean()),
                  *ratio(table(rows, m, 16.5, c)[q], table(rows, m, 16.5, c)["spacefill"])[:3]) for m in METRICS),
                  "| apex coverage {:.2f}, total {:.2f}".format(*(table(rows, "cover_" + k, 16.5, c)[q].mean() for k in ("apex", "total"))))
    p, _ = grid(dict(x=(0, 20), y=(0, 20)), 31, HEIGHTS)
    flat, zero = [], []
    for fam, i in ids:
        v = Surface(i, fam).values(p)
        t = v["total"].reshape(-1, len(HEIGHTS))
        flat.append(1e3 * np.sqrt(np.mean((t - t.mean(0)) ** 2)))
        zero.append(1e3 * np.sqrt(np.mean(v["apex"] ** 2)))
    print(f"\ntrivial answers: flat total energy, contrast error {np.exp(np.log(flat).mean()):.2f} meV; no apex energy {np.exp(np.log(zero).mean()):.2f} meV")
    print("ROBUST DONE")
