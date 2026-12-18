"""The measured CoPc/Au(111) map: policies at equal time, settings fixed on synthetic surfaces (settings.json).

The true energy is not known here: only the equilibrium frequency shift can be checked, on the first version's 12 168 points (8 heights).
One map is one sample. The eight orientations of the map (turns and mirrors) move the sampling pattern over the molecule and
show how much of a difference between policies is luck; they are not eight independent surfaces.
"""
import csv
import json
from multiprocessing import Pool

import h5py
import numpy as np

from surfaces import HERE, ROOT, simulator
from policies import FIRST_SCHEDULE, LOW_SCHEDULE, posterior_at, run

H5 = ROOT / "data/3.5/CoPc_Current_FrequencyShift_clean.h5"
OUT = ROOT / "outputs/c3_05"
HEIGHTS = (.15, .45, .85, 1.4, 2.2, 3.8, 6.5, 12.5)
S = json.loads((HERE / "settings.json").read_text())


def turned(a, o):
    a = a.transpose(1, 0, 2) if o & 4 else a
    return a[::-1 if o & 2 else 1, ::-1 if o & 1 else 1]


def job(args):
    o, name, policy, T, centers, kw = args
    arrays = {c: turned(np.load(OUT / f"copc_{c}.npy", mmap_mode="r"), o) for c in ("Current", "FrequencyShift")}
    with h5py.File(H5) as h:
        x, y, z = (h[a][:] for a in "xyz")
    iz = [int(np.argmin(abs(z - q))) for q in HEIGHTS]
    ix, iy = np.arange(len(x))[3:-3:5], np.arange(len(y))[4:-4:5]
    truth = np.stack([np.asarray(arrays["FrequencyShift"][:, :, i])[np.ix_(iy, ix)] for i in iz], -1).astype(float)
    X, Y, Z = np.meshgrid(x[ix], y[iy], z[iz], indexing="xy")
    with simulator(H5, arrays) as sim:
        basis, acq = run(sim, policy, T, seed=500 + o, centers=centers, k=2080., **kw)
    post, n = posterior_at(basis, acq)
    m, s = post.predict(basis.frequency(np.c_[X.ravel(), Y.ravel(), Z.ravel()]))
    e = m.reshape(truth.shape) - truth
    s = s.reshape(truth.shape)
    if o == 0:
        np.savez_compressed(OUT / f"copc_{name.replace(' ', '_')}_{T}_c{centers}.npz", truth=truth, pred=m.reshape(truth.shape), x=x[ix], y=y[iy],
                            z=z[iz], mu=post.mu, C=post.C, points=np.array([[q["estimate_x_a"], q["estimate_y_a"], q["estimate_z_a"]] for q in acq.obs]))
    return dict(config=name, orientation=o, T=T, centers=centers, targets=n, df=float(np.sqrt(np.mean(e ** 2))),
                constant=float(np.sqrt(np.mean((truth - truth.mean((0, 1))) ** 2))), cover_df=float(np.mean(abs(e) <= 1.96 * s)),
                invalid=sum(not q["valid"] for q in acq.obs), **{f"z{q}": float(np.sqrt(np.mean(e[:, :, i] ** 2))) for i, q in enumerate(HEIGHTS)})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for c in ("Current", "FrequencyShift"):
        if not (OUT / f"copc_{c}.npy").exists():
            with h5py.File(H5) as h:
                np.save(OUT / f"copc_{c}.npy", h[c][:])
    f = dict(S["focused"])
    f["schedule"] = dict(first_version=FIRST_SCHEDULE, low=LOW_SCHEDULE)[f["schedule"]]
    jobs = []
    for T in (8.2, 16.5):
        for c in sorted({S["centers"], 9}):
            for o in range(8):
                for q in ("random", "spacefill", "adaptive", "ordered", "planned"):
                    jobs.append((o, q, q, T, c, {}))
                jobs += [(o, "focused chosen", "focused", T, c, f), (o, "focused first_version", "focused", T, c, {})]
    with Pool(4) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    with open(OUT / "copc.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("COPC DONE")


if __name__ == "__main__":
    main()
