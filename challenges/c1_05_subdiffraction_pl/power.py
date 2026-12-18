#!/usr/bin/env python3
"""Could the blur scan of verify.py have missed real fine detail?  Simulated PL with a known answer.

Truth A: PL follows the sharp height (or the first version's sharp topography map) and only the 0.6 um optics blur it.
Truth B: PL follows the height smoothed to 2 um. Errors with the size and spatial correlation of the real residuals are added
(phase-randomised copies of the real residual map). Registration, folds and scan are the same as on the real data.
"""
import argparse, pathlib
import numpy as np
import verify as V
K = V.K

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=pathlib.Path, required=True)
ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results"))
ap.add_argument("--n", type=int, default=40)
a = ap.parse_args()
topo, tfp, shift, pl, raw, k, _ = K.load_data(a.data)
_, kr, _ = K.register_k(topo, k)
feat, _ = K.channels(topo, tfp, shift, kr, K.temporal_features(a.data))
P = V.Problem(topo, pl, feat)
q = P.register(V.CORE)[0]
rng, rows = np.random.default_rng(5), []
widths = [.6, .9, 1.2, 1.5, 1.8, 2.2, 2.6, 3.0]


def surrogate(e):
    f = np.fft.rfft2(e - e.mean())
    return np.fft.irfft2(np.abs(f) * np.exp(1j * np.angle(np.fft.rfft2(rng.normal(size=e.shape)))), s=e.shape)


for truth, chan in (("height@0.6", "height"), ("height@2.2", "height"), ("topography@0.6", "topography")):
    A = K.design(P.B[truth], q, .6)
    m, _ = K.fit_map(P.B[truth], A, pl, V.CORE, V.WIDE[truth])
    clean = K.observe(m, q)
    resid = (pl - clean)[4:18, 4:36]                                     # evaluation core only
    for i in range(a.n):
        sim = clean.copy()
        sim[4:18, 4:36] += surrogate(resid)
        S = V.Problem(topo, sim, feat)
        for geo in ("4 column strips (first version)", "8 blocks (2 x 4)"):
            lab, guard = V.split(geo)
            e = [V.rmse((sim - S.oof(f"{chan}@{w}", lab, guard))[V.CORE]) for w in widths]
            rows.append({"truth": truth, "sim": i, "folds": geo, "best_blur_um": widths[int(np.argmin(e))],
                         **{f"rmse_{w}": round(x, 2) for w, x in zip(widths, e)}})
    for geo in ("4 column strips (first version)", "8 blocks (2 x 4)"):
        r = [x for x in rows if x["truth"] == truth and x["folds"] == geo]
        b = np.array([x["best_blur_um"] for x in r])
        d = np.array([x["rmse_1.2"] - x["rmse_0.6"] for x in r])
        print(truth, geo, "best blur quartiles", np.percentile(b, [5, 25, 50, 75, 95]), "share >= 1.2:", np.mean(b >= 1.2), "share >= 1.8:", np.mean(b >= 1.8),
              "rmse(1.2)-rmse(0.6): median %.2f, 5-95%% %.2f %.2f" % (np.median(d), *np.percentile(d, [5, 95])), flush=True)
K.writecsv(a.out / "power_simulation.csv", rows)
