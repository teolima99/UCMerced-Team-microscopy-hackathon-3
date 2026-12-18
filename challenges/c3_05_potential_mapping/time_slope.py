"""Where does the error of the total energy sit, and does the fit leave too much freedom to the bulk part?

python time_slope.py read    repeats the 300 s of evenly spread points on the 30 test surfaces, keeps the readings (17 minutes, 330 MB)
python time_slope.py old     the same 30 surfaces, looked at before: error with a plane removed, and with stiffer bulk terms
python time_slope.py new     30 surfaces never used (300-314 of each family); stiffness 0.1 was chosen on the old ones, the others are printed beside it
python time_slope.py figure  energy_slope.png: the two surfaces of energy_map.png, both fits
The fit has five smooth bulk terms per decay length (two slopes, a twist, two bends). It expects each to be about 0.1-0.2 eV at the
closest height; "stiffness 0.1" expects ten times less. Nothing else changes.
"by evidence": the stiffness under which the readings of that surface are most likely, no truth needed. "apex only": our apex map, bulk part flat.
"new" does not run the simulator: the true frequency of the new surface at the points of an old run, plus the reading errors of that run.
"""
import sys

import numpy as np

from surfaces import HERE, Surface
from time_curve import HEIGHTS, OUT, WT, acquisitions
from reconstruct import EnergyBasis, grid

SCALES, TEST = (1., .3, .1, .03, 0.), range(200, 215)
TIMES = ((16.5, 9), (60., 12), (120., 12), (300., 12))                 # time, lateral functions as in time_settings.json
P, _ = grid(dict(x=(0, 20), y=(0, 20)), 31, HEIGHTS)
XY = P[::len(HEIGHTS), :2] / 10 - 1
FOLDER = OUT / "readings"


def remover(*cols):
    Q, _ = np.linalg.qr(np.stack(np.broadcast_arrays(np.ones(len(XY)), *cols), 1))
    return lambda e: e - Q @ (Q.T @ e)


MEAN, PLANE = remover(), remover(*XY.T)


def rms(e):
    return 1e3 * np.sqrt(np.mean(e ** 2))


def fit(d, y, t, centers, scale):
    """Energies on the grid with their standard deviations, and the log evidence of the readings (needs no truth)."""
    k = d["t"] <= t + 1e-6
    basis = EnergyBasis(dict(zip("xyz", d["b"])), float(d["f0"]), float(d["A"]), 1800., centers)
    bulk = basis.scale[basis.nap:].reshape(2, 6)
    bulk[:, 1:] *= scale
    basis.scale[basis.nap:] = bulk.ravel()
    loc, s = d["loc"][k], d["s"][k]
    A = np.einsum("j,ijk->ik", WT, basis.frequency(loc.reshape(-1, 3)).reshape(len(loc), 3, -1)) / s[:, None]
    M, r = np.eye(basis.n) + A.T @ A, A.T @ (y[k] / s)
    C = np.linalg.inv(M)
    mu = C @ r
    out = {}
    for q in ("total", "apex"):
        E = basis.energy(P, q)
        out[q] = E @ mu, np.sqrt(np.einsum("ij,ij->i", E @ C, E))
    return out, .5 * (r @ mu - np.linalg.slogdet(M)[1])


def plane_by_height(e):
    return e.reshape(-1, len(HEIGHTS))


def one(surf, d, y):
    """Rows (time, stiffness): contrast error total and apex, total with a plane removed, total level included, share inside the bars, evidence."""
    truth = surf.values(P)
    T, A = plane_by_height(truth["total"]), plane_by_height(truth["apex"])
    rows = {"flat": [rms(MEAN(T)), rms(MEAN(A)), rms(PLANE(T)), rms(T), np.nan, 0]}
    for t, c in TIMES:
        for s in SCALES:
            f, ev = fit(d, y, t, c, s)
            e, a = plane_by_height(f["total"][0]) - T, plane_by_height(f["apex"][0]) - A
            rows[t, s] = [rms(MEAN(e)), rms(MEAN(a)), rms(PLANE(e)), rms(e), np.mean(np.abs(e.ravel()) < 1.96 * f["total"][1]), ev]
            if s == 1:                                             # the rival: our apex map, bulk part taken as the same everywhere
                rows[t, "apex only"] = [rms(MEAN(plane_by_height(f["apex"][0]) - T)), rows[t, s][1], rms(PLANE(plane_by_height(f["apex"][0]) - T)), np.nan, np.nan, 0]
        best = max(SCALES, key=lambda s: rows[t, s][5])
        rows[t, "by evidence"] = rows[t, best]
    return rows


def table(name, res):
    rng = np.random.default_rng(0)
    for fam in (None, "exp", "morse"):
        R = [r for f, r in res if fam in (None, f)]
        flat = np.array([r["flat"] for r in R])
        print(f"\n{name}, {fam or 'both families'}, {len(R)} surfaces, meV. Flat map: total {flat[:, 0].mean():.1f}, apex {flat[:, 1].mean():.1f}, total with a plane removed {flat[:, 2].mean():.1f}")
        for t, _ in TIMES:
            for s in SCALES + ("by evidence", "apex only"):
                v = np.array([r[t, s] for r in R])
                diff = v[:, 0] - flat[:, 0]
                b = diff[rng.integers(0, len(R), (4000, len(R)))].mean(1)
                print(f"  {t:5} s stiffness {s!s:11s} total {v[:, 0].mean():5.1f}, minus flat {diff.mean():5.1f} [{np.percentile(b, 2.5):5.1f}, {np.percentile(b, 97.5):5.1f}], good {np.sum(v[:, 0] < .5 * flat[:, 0]):2d}, "
                      f"worse than flat {np.sum(diff > 0):2d} | apex {v[:, 1].mean():4.1f} | plane removed {v[:, 2].mean():4.1f}, good {np.sum(v[:, 2] < .5 * flat[:, 2]):2d} | level included {v[:, 3].mean():5.1f} | in the bars {v[:, 4].mean():.0%}")


def read():
    FOLDER.mkdir(parents=True, exist_ok=True)
    for sid in TEST:
        for fam in ("exp", "morse"):
            for _, _, acq, b, md in acquisitions(sid, fam, ("spacefill",), (300.,)):
                o = [q for q in acq.obs if q["valid"]]
                np.savez(FOLDER / f"{fam}_{sid}.npz", loc=[q["locations"] for q in o], y=[q["corrected_df_hz"] for q in o], s=[q["sigma_hz"] for q in o],
                         t=[q["t_s"] for q in o], f0=md["resonance_frequency"], A=md["oscillation_amplitude"], b=[b[c] for c in "xyz"])
            print(fam, sid, flush=True)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from time_curve import load
    from time_figure import NAMES, typical
    fig, axs = plt.subplots(2, 3, figsize=(9, 6), layout="constrained")
    for row, fam in zip(axs, ("exp", "morse")):
        sid = typical(load("test"), fam)
        z = np.load(FOLDER / f"{fam}_{sid}.npz")
        d = {k: z[k] for k in z.files}
        near = lambda e: 1e3 * MEAN(plane_by_height(e))[:, 0].reshape(31, 31)
        ims = [near(Surface(sid, fam).values(P)["total"])] + [near(fit(d, d["y"], 300., 12, s)[0]["total"][0]) for s in (1., .1)]
        lim = np.abs(ims[0]).max()
        for ax, im, title in zip(row, ims, ("TRUE", "Fit as fixed before the test", "Bulk part ten times stiffer")):
            h = ax.imshow(im, origin="lower", extent=(0, 20, 0, 20), vmin=-lim, vmax=lim, cmap="RdBu_r")
            ax.set_title(title + (f"\nerror {np.sqrt(np.mean((im - ims[0]) ** 2)):.0f} meV" if im is not ims[0] else f"\na flat map has error {np.sqrt(np.mean(im ** 2)):.0f} meV"), fontsize=10)
            ax.set_xticks([0, 10, 20])
            ax.set_yticks([0, 10, 20])
            ax.set_xlabel("x (Å)")
        row[0].set_ylabel(f"TOTAL energy\n{NAMES[fam]}\ny (Å)")
        fig.colorbar(h, ax=row, label="meV, mean removed", shrink=.85, extend="both")
        print(fam, sid)
    fig.savefig(HERE / "energy_slope.png", dpi=110)


def main():
    if sys.argv[1] in ("read", "figure"):
        return globals()[sys.argv[1]]()
    jobs = {"old": [("the 30 test surfaces", 0, 1)], "new": [("new surfaces", 100, 1), ("new surfaces, slopes of the bulk part three times steeper", 100, 3)]}[sys.argv[1]]
    for name, shift, steep in jobs:
        res = []
        for fam in ("exp", "morse"):
            for sid in TEST:
                d = np.load(FOLDER / f"{fam}_{sid}.npz")
                d = {k: d[k] for k in d.files}
                exact = lambda s: s.values(d["loc"].reshape(-1, 3))["df"].reshape(-1, 3) @ WT
                for new in (sid + shift,):
                    surf, y = Surface(new, fam), d["y"]
                    surf.tilt = surf.tilt * steep
                    if shift:
                        y = exact(surf) + d["y"] - exact(Surface(sid, fam))
                    res.append((fam, one(surf, d, y)))
        table(name, res)


if __name__ == "__main__":
    main()
