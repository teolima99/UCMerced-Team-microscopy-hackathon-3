"""python vacuum_check.py [SEEDS] [WORKERS] -> results/vacuum_check.csv
Can an area without specimen, inside the object hologram, reveal a reference that is wrong by the same slope in every frame? The specimen phase is set to
zero in the top rows. There the same left-right difference must be zero; if it is not, within its own 95 % error bar, the accepted result is refused."""
import csv, sys
from multiprocessing import Pool
import numpy as np
from scenes import simulate
from trust import LOOKS, TOL, Geometry, analyse, decide

GEO, EMPTY = Geometry(), Geometry()
g = np.zeros((128, 128)); g[4:20, 80:112] = 1; g[4:20, 16:48] = -1           # 16 rows instead of 43: a less precise number
EMPTY.g, EMPTY.path = g / g.clip(0).sum(), (slice(4, 20), slice(16, 112))
y, x = np.indices((128, 128)) / 128
ROW = np.arange(128)
MASK = np.clip((ROW - 24) / 14, 0, 1) * np.clip((127 - ROW) / 14, 0, 1)       # no specimen in rows 0-24, full from row 38 to 113


def one(job):
    seed, counts, slope = job
    phase = simulate(seed, counts=counts, pairs=1)[2] * MASK[:, None]
    rng = np.random.default_rng([seed, 78])
    back = 0.12 * np.cos(2 * np.pi * y) + 0.07 * np.sin(2 * np.pi * x)
    o, r = (rng.poisson(counts * (1 + 0.35 * np.cos(2 * np.pi * 28 * x + p)), size=(16, 128, 128)) for p in (back + phase, back + slope * 2 * (x - 0.5)))
    Do, Dr = (np.array([GEO.spectrum(i) for i in s]) for s in (o, r))
    for n in LOOKS:
        q = analyse(Do[:n], Dr[:n], GEO); d, _ = decide(q, n)
        if d != "acquire_more": break
    e = analyse(Do[:n], Dr[:n], EMPTY)
    a, wrong, b = d == "accept", abs(q["value"] - GEO.measure(phase)) > TOL, decide(q, n, empty=[e])[0] == "accept"
    return counts, slope, a, a and wrong, b, b and wrong, e["half"]


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as p:
        R = np.array(p.map(one, [(9000 + s, c, t) for c in (15, 50) for t in (0.0, 0.06, 0.12) for s in range(N)], chunksize=4), float)
    with open("results/vacuum_check.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("counts,reference_error_rad,scenes,accepted,wrongly_accepted,accepted_with_check,wrongly_accepted_with_check,error_bar_of_check_rad".split(","))
        for c in (15, 50):
            for t in (0.0, 0.06, 0.12):
                q = R[(R[:, 0] == c) & (R[:, 1] == t)]
                w.writerow([c, t, len(q)] + [f"{v:.4g}" for v in q[:, 2:].mean(axis=0)])
    print(open("results/vacuum_check.csv").read())
