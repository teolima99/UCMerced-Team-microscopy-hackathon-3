#!/usr/bin/env python3
"""Is the smooth map as good as the sharp one, where does the support in the data end, and how often is the stated band right?

Rules written before the first run:
  R1  Width: the AFM maps are smoothed so that their total blur is 1.5 um (verify.py saw this width on the core, so the core is not a
      clean test of it). Clean test: the border pixels, not used as a test before (the final maps are fitted
      on them too); here the fit uses the core only, one pixel apart. The smooth map is the answer if its error there is not larger than that of the sharp one. Also reported: width chosen on the inner folds only.
  R2  Scale: the prediction is cut into bands of detail. Weight of a band in the measured PL on left-out strips: 1 = there as drawn,
      0 = not there. A band is supported if the 95 % interval of its weight excludes 0.
      Added after the first run: these bands look too alike for one fit (weights of +-30), so R2 decides nothing. R2b asks the simpler
      question, one width at a time: weight of everything finer than w, next to the smooth part with a free weight.
  R3  Band of 90 %. A: spread of refits + error on the training pixels (the first version's formula). B: the same spread + error on left-out
      blocks inside the training pixels. A is kept if it holds at least 85 % of the unseen pixels on the strips and on the border;
      otherwise B is published, with its own coverage, good or bad. Below 85 % a band is called too narrow.
"""
import argparse, json, pathlib
import numpy as np
from scipy import ndimage as ndi
import verify as V
K = V.K
SHARP, SMOOTH, STRIPS, BLOCKS = "topography", "topography@1.5", "4 column strips (first version)", "8 blocks (2 x 4)"
Z90 = 1.645


def band(P, kind, train, seed, draws=30):
    """Mean prediction, spread of the refits, and the two error terms. Nothing outside `train` is used."""
    q, _ = P.register(train)
    E, EP, _ = K.ensemble(P.B[kind], P.topo, P.pl, train, q, 4.0, draws, seed)
    mean, sd = EP.mean(0), EP.std(0, ddof=1)
    inside = V.rmse((P.pl - mean)[train])
    cols = np.unique(V.COL[train])                                       # left-out blocks inside the training pixels: 4 groups of columns
    e = []
    for part in np.array_split(cols, 4):
        te = train & np.isin(V.COL, part)
        e.append((P.pl - P.afm(kind, train & ~ndi.binary_dilation(te, iterations=1)))[te])
    return mean, sd, inside, V.rmse(np.concatenate(e)), E


def main(data, out):
    topo, tfp, shift, pl, raw, k, _ = K.load_data(data)
    _, kr, _ = K.register_k(topo, k)
    feat, _ = K.channels(topo, tfp, shift, kr, K.temporal_features(data))
    P, res = V.Problem(topo, pl, feat), {}
    q = P.register(V.CORE)[0]
    vm = K.valid(q)
    ring = vm & ~ndi.binary_dilation(V.CORE, iterations=1)

    # R1
    r1 = {"border pixels": int(ring.sum())}
    for m in ["mean", "idw", "plane", "quadratic", "height", SHARP] + [f"topography@{w}" for w in V.WIDTHS[1:]]:
        r1[m] = round(V.rmse((pl - P.predict(m, V.CORE))[ring]), 2)
    d = (pl - P.predict(SHARP, V.CORE)) ** 2 - (pl - P.predict(SMOOTH, V.CORE)) ** 2
    ids = (V.ROW // 4) * 100 + V.COL // 4
    rng = np.random.default_rng(0)
    def boot(f, mask, n=4000):
        u = np.unique(ids[mask]); groups = [np.flatnonzero((ids == g) & mask) for g in u]
        return np.percentile([f(np.concatenate([groups[i] for i in rng.integers(len(u), size=len(u))])) for _ in range(n)], [2.5, 97.5], axis=0)
    a, b = (pl - P.predict(SHARP, V.CORE)).ravel(), (pl - P.predict(SMOOTH, V.CORE)).ravel()
    best = min(("mean", "idw", "plane", "quadratic"), key=r1.get)               # the strongest one on these pixels, against us
    c = (pl - P.predict(best, V.CORE)).ravel()
    r1["gain of smooth over the best map without AFM"] = {"baseline": best, "gain": round(1 - r1[SMOOTH] / r1[best], 3),
                                                          "95 %": boot(lambda i: 1 - V.rmse(b[i]) / V.rmse(c[i]), ring).round(3).tolist()}
    r1["share of 2 um border blocks where smooth is better"] = float(np.mean([d.flat[(ids == g).ravel() & ring.ravel()].mean() > 0 for g in np.unique(ids[ring])]))
    r1["sharp minus smooth, 95 %"] = boot(lambda i: V.rmse(a[i]) - V.rmse(b[i]), ring).round(2).tolist()
    for geo in (STRIPS, "4 column strips, guard 3 px", BLOCKS, "2 row halves"):
        lab, guard = V.split(geo)
        s, f = P.oof(SHARP, lab, guard), P.oof(SMOOTH, lab, guard)
        n, chosen = P.nested([(f"topography@{w}", 1.0) for w in V.WIDTHS], lab, guard)
        x, y = (pl - s).ravel(), (pl - f).ravel()
        r1[geo] = {"sharp": round(V.rmse(x.reshape(pl.shape)[V.CORE]), 2), "smooth": round(V.rmse(y.reshape(pl.shape)[V.CORE]), 2),
                   "width chosen inside": round(V.rmse((pl - n)[V.CORE]), 2), "chosen": chosen,
                   "sharp minus smooth, 95 %": boot(lambda i: V.rmse(x[i]) - V.rmse(y[i]), V.CORE).round(2).tolist()}
    res["R1 smooth against sharp, error in counts"] = r1
    print(json.dumps(r1, indent=1), flush=True)

    # R2
    r2 = {}
    edges = [.6, .9, 1.2, 1.5, 2.2, 3.0, 4.0]
    lab, guard = V.split(STRIPS)
    for m in ("height", SHARP):
        layers = np.zeros((len(edges), *pl.shape))
        for f in range(4):
            tr, te = V.train_mask(lab, guard, [f]), lab == f
            qf, _ = P.register(tr)
            hr = K.fit_map(P.B[m], K.design(P.B[m], qf, .6), pl, tr, V.ALPHA[m])[0]
            for i, w in enumerate(edges):
                layers[i][te] = K.observe(K.blur(hr, np.sqrt(w * w - .36)) if w > .6 else hr, qf)[te]
        bands = np.concatenate([layers[:-1] - layers[1:], layers[-1:]])
        X = np.concatenate([bands.reshape(len(edges), -1), [(lab == f).ravel() for f in range(4)]]).T.astype(float)   # one mean per strip
        fit = lambda i: np.linalg.lstsq(X[i], pl.ravel()[i], rcond=None)[0][:len(edges)]
        c, ci = fit(np.flatnonzero(V.CORE)), boot(fit, V.CORE)
        names = [f"{x}-{y} um" for x, y in zip(edges, edges[1:])] + [">4 um"]
        r2[m] = {n: {"weight": round(c[i], 2), "lo95": round(ci[0][i], 2), "hi95": round(ci[1][i], 2),
                     "size_counts": round(float(bands[i][V.CORE].std()), 1)} for i, n in enumerate(names)}
        two = {}
        for i, w in enumerate(edges[1:], 1):
            Z = np.concatenate([[(layers[0] - layers[i]).ravel(), layers[i].ravel()], X.T[len(edges):]]).T
            one = lambda j: np.linalg.lstsq(Z[j], pl.ravel()[j], rcond=None)[0][0]
            lo, hi = boot(one, V.CORE)
            two[f"finer than {w} um"] = {"weight": round(one(np.flatnonzero(V.CORE)), 2), "lo95": round(lo, 2), "hi95": round(hi, 2),
                                          "size_counts": round(float((layers[0] - layers[i])[V.CORE].std()), 1)}
        res.setdefault("R2b weight of all detail finer than w", {})[m] = two
        print(m, json.dumps(two), flush=True)
    res["R2 weight of each band of detail in the measured PL"] = r2
    print(json.dumps(r2, indent=1), flush=True)

    # R3
    r3 = {}
    cases = [(g, *V.split(g)) for g in (STRIPS, BLOCKS)]
    for m in (SMOOTH, SHARP):
        for geo, lab, guard in cases + [("border", None, None)]:
            runs = [(V.CORE, ring)] if lab is None else [(V.train_mask(lab, guard, [f]), lab == f) for f in range(lab.max() + 1)]
            spread, err = [], []
            hit, rows = {"spread only": [], "A": [], "B": []}, []
            inb = np.full(pl.shape, np.nan)                                  # inside band B, per unseen pixel
            for f, (tr, te) in enumerate(runs):
                mean, sd, ein, eout, _ = band(P, m, tr, 120 + f)
                e = abs(pl - mean)[te]
                spread.append(sd[te]); err.append(e)
                h = {"spread only": Z90 * sd[te], "A": Z90 * np.hypot(sd, ein)[te], "B": Z90 * np.hypot(sd, eout)[te]}
                for n in h:
                    hit[n].append(e <= h[n])
                inb[te] = e <= h["B"]
                rows.append({n: round(float((e <= h[n]).mean()), 3) for n in h} | {"half width A": round(float(h["A"].mean())), "half width B": round(float(h["B"].mean()))})
            r3[f"{m} | {geo}"] = {"inside": {n: round(float(np.concatenate(v).mean()), 3) for n, v in hit.items()},
                                     "B, 95 % interval": boot(lambda i: inb.ravel()[i].mean(), ~np.isnan(inb)).round(3).tolist(),
                                     "correlation of spread and error": round(K.corr(np.concatenate(spread), np.concatenate(err)), 2), "parts": rows}
            if m == SMOOTH and geo == STRIPS:
                oof = np.full((2, *pl.shape), np.nan)
                for f, (tr, te) in enumerate(runs):
                    mean, sd, ein, eout, _ = band(P, m, tr, 120 + f)
                    oof[0][te], oof[1][te] = mean[te], Z90 * np.hypot(sd, eout)[te]
            print(m, geo, json.dumps(r3[f"{m} | {geo}"]), flush=True)
    keep = all(r3[f"{SMOOTH} | {g}"]["inside"]["A"] >= .85 for g in (STRIPS, "border"))
    r3["published band"] = "A" if keep else "B"
    res["R3 share of unseen pixels inside the 90 % band"] = r3

    # the published maps: fit on all pixels that both instruments see
    maps = {}
    for m, n in ((SMOOTH, "smooth"), (SHARP, "sharp")):
        _, _, ein, eout, _ = band(P, m, vm, 701, 2)
        E, _, _ = K.ensemble(P.B[m], topo, pl, vm, q, 4.0, 60, 701)
        maps[n] = K.fit_map(P.B[m], K.design(P.B[m], q, .6), pl, vm, 4.0)[0]
        maps[n + "_spread"] = E.std(0, ddof=1)
        maps[n + "_half90"] = Z90 * np.hypot(maps[n + "_spread"], ein if keep else eout)
    x, y = K.transform(*(np.stack([K.PX[vm], K.PY[vm]])), q)
    seen = (abs(K.X) < 8) & (abs(K.Y) < 3.5)
    far = np.min(np.hypot(K.X[..., None] - x, K.Y[..., None] - y), -1) > .5    # no optical pixel within 0.5 um
    s = maps["sharp"] - maps["smooth"]
    res["maps"] = {"half width of the band, counts (min, median, max)": np.percentile(maps["smooth_half90"][~far], [0, 50, 100]).round(1).tolist(),
                   "spread of refits, smooth, counts (min, median, max)": np.percentile(maps["smooth_spread"][~far], [0, 50, 100]).round(1).tolist(),
                   "sd of sharp minus smooth, counts": round(float(s[seen].std()), 1),
                   "share of the sharp map inside the band of the smooth one": round(float((abs(s) <= maps["smooth_half90"])[seen].mean()), 3),
                   "share of the sharp map inside 1.645 x spread only": round(float((abs(s) <= Z90 * maps["smooth_spread"])[seen].mean()), 3)}
    print(json.dumps(res["maps"], indent=1))
    (out / "support.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / "smooth_map.npz", **{k: v.astype(np.float32) for k, v in maps.items()}, no_optical_pixel=far, registration=q,
                        unseen=oof[0], unseen_half90=oof[1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results"))
    a = ap.parse_args()
    main(a.data, a.out)
