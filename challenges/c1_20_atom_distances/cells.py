"""python cells.py KIND FIRST LAST FOLDER   simulate crystals and save them (one .npz each, existing ones are skipped).
train, val   three packets, every layer and every column displaced at random (val: other random numbers)
gap          perfect crystals with another gap: what the test on unseen crystals uses          moved   as train, other random numbers, more phonon snapshots
sto          SrTiO3 [001], columns displaced at random"""
import sys, time, pathlib
import numpy as np
from multislice import *
BASE = dict(train=1000, val=2000, gap=3000, moved=4000, sto=5000)


def gap_crystal(k):
    """Gap changed by -30 ... +30 pm, the other heights by up to 10 pm (rms); k = 0 is the organisers' crystal."""
    o = np.random.default_rng(BASE["gap"] + k); c = np.array(REF)
    if k: c[1:] += o.normal(0, .10, 4).clip(-.2, .2); c[0] = c[3] + c[4] + (REF[0] - REF[3] - REF[4]) + (-.30, -.20, -.10, -.05, .05, .10, .20, .30)[(k - 1) % 8]
    return tuple(c)


def optics(o): return dict(alpha=o.uniform(21, 29), sig=o.uniform(.07, .13), inner=o.uniform(50, 80))      # training sees many microscopes, not one


def make(kind, k):
    seed = BASE[kind] + k; o = np.random.default_rng(seed)
    if kind == "gap":
        c = gap_crystal(k); e, x, y, d, s, l, cell = columns([c] * 3); n = (18, 2 * int(np.ceil(c[0] / .19 / 2))); a = scan(e, x, y, d, cell, (B / 2, c[0]), fp=8, seed=seed, grid=n); a = np.concatenate([np.roll(a, 24 * q, 1) for q in range(3)], 2); a = np.tile(a, (1, 6, 1))
    elif kind == "sto":
        u = 3.905; w = o.uniform(0, .15); i, j = (q.ravel() for q in np.meshgrid(range(5), range(5))); z = 0 * i; mv = o.normal(0, w, (50, 2)).clip(-.4, .4); x = np.r_[i, i + .5] * u + mv[:, 0]; y = np.r_[j, j + .5] * u + mv[:, 1]; cell = (5 * u, 5 * u, u); s = np.r_[z, z + 1]; l = s + 1
        e = ["Sr"] * 25 + ["Ti"] * 25 + ["O"] * 75; X = np.r_[x, x[25:], i + .5, i + 0.] % 5; X = np.r_[x, x[25:], (i + .5) * u, i * u] % cell[0]; Y = np.r_[y, y[25:], j * u, (j + .5) * u] % cell[1]; d = np.r_[z, z + .5, z, z + .5, z + .5] * u + u / 4
        a = scan(e, X, Y, d, cell, fp=2, seed=seed, **optics(o), NS=(52, 102, 154, 204, 256)); x, y = x % cell[0], y % cell[1]
    else:
        cs, mv = vary(o); e, x, y, d, s, l, cell = columns(cs, move=mv); a = scan(e, x, y, d, cell, fp=6 if kind == "moved" else 2, seed=seed, **({} if kind == "moved" else optics(o)))
    return dict(a=a.astype(np.float32), cell=np.array(cell), p=np.stack([x, y], 1), site=s, layer=l)


if __name__ == "__main__":
    kind, i, j, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), pathlib.Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
    for k in range(i, j):
        f = out / f"{kind}_{k:03d}.npz"
        if f.exists(): continue
        t = time.time(); r = make(kind, k); np.savez_compressed(out / (f.stem + ".tmp.npz"), **r); (out / (f.stem + ".tmp.npz")).rename(f); print(f.name, r["a"].shape, "mean", r["a"].mean((1, 2)).round(4), "%.0f s" % (time.time() - t), flush=True)
    print("CELLS DONE", kind, i, j, flush=True)
