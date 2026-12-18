#!/usr/bin/env python3
"""Checks on the first version's AFM-guided PL reconstruction (first_version/run_pipeline.py, used unchanged as a library).

Every number is an error on optical pixels that were held out of both the registration and the fit.
  1. fair baselines: plane, quadratic, kriging (optical only) and one linear term in height
  2. four fold geometries
  3. nested selection: the model is chosen on inner folds, never on the fold that gives the error
  4. why the first strip fails
  5. spatial block bootstrap of the gain
  6. controls: the same AFM map against wrong places of the wide optical image, and flipped AFM maps
  7. what the optical data can say about detail finer than the optical blur
"""
import argparse, csv, json, pathlib, sys, warnings
import numpy as np
from scipy import ndimage as ndi
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

sys.path.insert(0, str(pathlib.Path(__file__).parent / "first_version"))
import run_pipeline as K

CORE, PX, PY = K.CORE, K.PX, K.PY
ROW, COL = np.indices(CORE.shape)
FIRST = ["topography", "afm", "hybrid"]
WIDTHS = [.6, .9, 1.2, 1.5, 1.8, 2.2, 2.6, 3.0, 4.0]           # um, total blur FWHM tried for the AFM channels
ALPHA = {"spatial": 3.0, "topography": 4.0, "afm": 12.0, "hybrid": 10.0, "height": 1e-6, "height_coarse": 1e-6,
         "height+plane": 1e-6, "topography+plane": 4.0}
WIDE = {f"{m}@{w}": ALPHA[m] for m in ("height", "topography") for w in WIDTHS}
OPTICAL = ["mean", "idw", "plane", "quadratic", "kriging"]


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


# ---------------------------------------------------------------- folds
def split(kind):
    """Label map of the held-out blocks (-1 outside the evaluation core) and the guard in optical pixels."""
    r, c = ROW - ROW[CORE].min(), COL - COL[CORE].min()          # the core is 14 x 32 pixels
    lab, guard = {"4 column strips (first version)": (c // 8, 1), "4 column strips, guard 3 px": (c // 8, 3),
                  "8 blocks (2 x 4)": ((r // 7) * 4 + c // 8, 1), "2 row halves": (r // 7, 1)}[kind]
    return np.where(CORE, lab, -1), guard


def train_mask(lab, guard, held):
    """Everything in the core that is not held out and not within the guard of a held-out pixel."""
    return CORE & ~ndi.binary_dilation(np.isin(lab, held), iterations=guard)


# ---------------------------------------------------------------- models
class Problem:
    def __init__(self, topo, pl, feat):
        self.topo, self.pl = topo, pl
        plane = [K.robust(K.X), K.robust(K.Y)]
        self.B = {m: K.basis(feat, m) for m in ["spatial"] + FIRST}
        self.B["height"] = feat[:1]
        self.B["height_coarse"] = np.stack([K.robust(K.blur(feat[0], 1.2))])     # height without fine detail
        self.B["height+plane"] = np.stack([feat[0], *plane])
        self.B["topography+plane"] = np.concatenate([self.B["topography"], plane])
        for m in ("height", "topography"):                          # same channels with their fine detail removed first
            for w in WIDTHS:
                self.B[f"{m}@{w}"] = np.stack([K.blur(z, np.sqrt(w * w - .36)) if w > .6 else z for z in self.B[m]])
        self.cache = {}

    def register(self, train):
        key = train.tobytes()
        if key not in self.cache:
            self.cache[key] = (K.register_pl(self.topo, self.pl, train)[0], {})
        return self.cache[key]

    def afm(self, kind, train, scale=1.0):
        """the first version's method: register on the training pixels, fit through the optical blur, predict the optical image."""
        q, designs = self.register(train)
        if kind not in designs:
            designs[kind] = K.design(self.B[kind], q, .6)
        return K.observe(K.fit_map(self.B[kind], designs[kind], self.pl, train, {**ALPHA, **WIDE}[kind] * scale)[0], q)

    def optical(self, kind, train):
        """Baselines that never see the AFM."""
        y, out = self.pl[train], np.zeros(self.pl.shape)
        if kind == "mean":
            return out + y.mean()
        if kind == "idw":
            d2 = (PX[..., None] - PX[train]) ** 2 + (PY[..., None] - PY[train]) ** 2
            w = 1 / np.maximum(d2, .25) ** 1.5
            return w @ y / w.sum(-1)
        if kind in ("plane", "quadratic"):
            t = [np.ones_like(PX), PX, PY] + ([PX**2, PY**2, PX * PY] if kind == "quadratic" else [])
            A = np.stack(t, -1)
            return A @ np.linalg.lstsq(A[train], y, rcond=None)[0]
        xy = np.stack([PX, PY], -1)
        k = ConstantKernel(1.0, (.05, 20)) * RBF([2, 2], (.3, 30)) + WhiteKernel(.2, (1e-3, 2))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g = GaussianProcessRegressor(k, normalize_y=True, random_state=0).fit(xy[train], y)
        return g.predict(xy.reshape(-1, 2)).reshape(PX.shape)

    def predict(self, kind, train, scale=1.0):
        return self.optical(kind, train) if kind in OPTICAL else self.afm(kind, train, scale)

    def oof(self, kind, lab, guard):
        out = np.full(self.pl.shape, np.nan)
        for f in range(lab.max() + 1):
            te = lab == f
            out[te] = self.predict(kind, train_mask(lab, guard, [f]))[te]
        return out

    def nested(self, options, lab, guard):
        """For each outer fold choose (model, ridge scale) on folds made of the remaining blocks only."""
        out, chosen, n = np.full(self.pl.shape, np.nan), [], lab.max() + 1
        for f in range(n):
            if n > 2:
                inner, ilab = [g for g in range(n) if g != f], lab
            else:                                                   # two halves: cut the training half in 4 strips
                ilab = np.where(lab == f, 9, np.where(CORE, (COL - COL[CORE].min()) // 8, -1))
                inner = range(4)
            cost = []
            for kind, s in options:
                e = []
                for g in inner:
                    te = ilab == g
                    tr = train_mask(ilab, guard, [g, f if n > 2 else 9])
                    e.append((self.pl - self.predict(kind, tr, s))[te])
                cost.append(rmse(np.concatenate(e)))
            kind, s = options[int(np.argmin(cost))]
            chosen.append(f"{kind} x{s:g}")
            te = lab == f
            out[te] = self.predict(kind, train_mask(lab, guard, [f]), s)[te]
        return out, chosen


# ---------------------------------------------------------------- bootstrap
def block_bootstrap(err_model, err_base, block, n=10000, seed=0):
    """Paired circular block bootstrap on the 14 x 32 error maps; returns the gain 1 - RMSE_model / RMSE_base."""
    r0, c0 = ROW[CORE].min(), COL[CORE].min()
    a, b = [(e[r0:r0 + 14, c0:c0 + 32]) ** 2 for e in (err_model, err_base)]
    br, bc = block
    wrap = lambda z: np.pad(z, ((0, br - 1), (0, bc - 1)), mode="wrap")      # every pixel has the same weight
    win = lambda z: np.lib.stride_tricks.sliding_window_view(wrap(z), block).sum((-1, -2)).ravel()
    wa, wb = win(a), win(b)
    i = np.random.default_rng(seed).integers(len(wa), size=(n, int(np.ceil(14 * 32 / (br * bc)))))
    g = 1 - np.sqrt(wa[i].sum(1) / wb[i].sum(1))
    return [float(v) for v in np.percentile(g, [2.5, 50, 97.5])]


def correlation_length(e):
    """Lag in um at which the autocorrelation of the error map falls below 1/e, along columns and along rows."""
    z = e[ROW[CORE].min():ROW[CORE].max() + 1, COL[CORE].min():COL[CORE].max() + 1]
    z = z - z.mean()
    ac = lambda k, ax: np.mean(np.take(z, range(k, z.shape[ax]), ax) * np.take(z, range(z.shape[ax] - k), ax)) / z.var()
    return [next((k * .5 for k in range(1, 12) if ac(k, ax) < np.exp(-1)), 6.0) for ax in (1, 0)]


def lifetime_check(data, P, feat):
    """Six lifetimes against single channels at the sites: exact permutation p-values (720 orders)."""
    from itertools import permutations
    c = np.genfromtxt(data / "PL_brightness_label_coords.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    tau = np.array([K.fit_trace(data / f"{t}{i % 3 + 1}_640nm_histogram_data.txt", 900 + i)[0]["mean_lifetime_ns_helper_axis"]
                    for i, t in enumerate(c["type"])])
    q = P.register(CORE)[0]
    x, y = (c["PL_x_col"] - 19.5) * .5, (c["PL_y_row"] - 10.5) * .5
    v = {"PL at the site": c["PL_value"], **{n: K.observe(feat[i], q, .6, x, y) for n, i in (("height", 0), ("tfp", 4), ("shift", 6))}}
    perms = np.array(list(permutations(range(6))))
    out = {"lifetimes_ns": tau.tolist(), "site_height_std_units": v["height"].tolist()}
    for n, a in v.items():
        z, t = (a - a.mean()) / a.std(), (tau - tau.mean()) / tau.std()
        out[n] = {"pearson": float(np.mean(z * t)), "p_exact": float(np.mean(abs((z[perms] * t).mean(1)) >= abs(np.mean(z * t)) - 1e-12))}
    return out


def main(data, out):
    out.mkdir(parents=True, exist_ok=True)
    topo, tfp, shift, pl, raw, k, _ = K.load_data(data)
    _, kr, _ = K.register_k(topo, k)
    extra = K.temporal_features(data)
    feat, names = K.channels(topo, tfp, shift, kr, extra)
    P, res = Problem(topo, pl, feat), {}

    # 1-3. baselines, geometries, nested selection
    table, oofs, scan = [], {}, []
    options_k = [(m, 1.0) for m in FIRST]
    options_w = [(m, s) for m in FIRST + ["topography+plane"] for s in (.1, 1.0, 10.0, 100.0)] + \
                [("height", 1.0), ("height+plane", 1.0)]
    for geo in ["4 column strips (first version)", "4 column strips, guard 3 px", "8 blocks (2 x 4)", "2 row halves"]:
        lab, guard = split(geo)
        maps = {m: P.oof(m, lab, guard) for m in OPTICAL + list(ALPHA)}
        maps["nested, the first version's 3 models"], c1 = P.nested(options_k, lab, guard)
        maps["nested, all AFM models"], c2 = P.nested(options_w, lab, guard)
        maps["nested, height with fitted blur"], c3 = P.nested([(f"height@{w}", 1.0) for w in WIDTHS], lab, guard)
        for m in WIDE:
            scan.append({"folds": geo, "channels": m.split("@")[0], "blur_fwhm_um": float(m.split("@")[1]),
                         "rmse": round(rmse((pl - P.oof(m, lab, guard))[CORE]), 2)})
        oofs[geo] = maps
        res[f"nested choices | {geo}"] = {"first_version": c1, "all": c2, "height blur": c3}
        for m, p in maps.items():
            table.append({"folds": geo, "model": m, "rmse": round(rmse((pl - p)[CORE]), 2), "r2": round(r2(pl[CORE], p[CORE]), 3),
                          **{f"rmse_fold{f + 1}": round(rmse((pl - p)[lab == f]), 1) if f <= lab.max() else "" for f in range(8)}})
            print(table[-1], flush=True)
        print(c1, c2, flush=True)
    K.writecsv(out / "heldout_errors.csv", table)
    K.writecsv(out / "blur_scan.csv", scan)

    # 4. why strip 1 fails
    lab, guard = split("4 column strips (first version)")
    diag = []
    for f in range(4):
        te, tr = lab == f, train_mask(lab, guard, [f])
        q, _ = P.register(tr)
        h = K.observe(K.flatten(topo) * 1e9, q)
        slope, icpt = np.polyfit(h[te], pl[te], 1)
        row = {"strip": f + 1, "pl_mean": pl[te].mean(), "pl_sd": pl[te].std(), "height_mean_nm": h[te].mean(), "height_sd_nm": h[te].std(),
               "share_outside_training_height": np.mean((h[te] < h[tr].min()) | (h[te] > h[tr].max())),
               "slope_inside_strip": slope, "pl_at_zero_height_inside_strip": icpt, "training_slope": np.polyfit(h[tr], pl[tr], 1)[0],
               "training_pl_at_zero_height": np.polyfit(h[tr], pl[tr], 1)[1]}
        for m in ("topography", "height", "height+plane"):
            e = (pl - oofs["4 column strips (first version)"][m])[te]
            row |= {f"{m}_bias": e.mean(), f"{m}_rmse_without_bias": e.std(), f"{m}_r2": r2(pl[te], pl[te] - e)}
        diag.append({a: (round(float(b), 3)) for a, b in row.items()})
        print(diag[-1], flush=True)
    K.writecsv(out / "strip_diagnosis.csv", diag)
    res["wide_optical_image_percentiles_10_50_90"] = np.percentile(raw, [10, 50, 90]).tolist()

    # 5. intervals
    boot = []
    for geo, maps in oofs.items():
        for m in ("topography", "nested, the first version's 3 models", "nested, all AFM models", "nested, height with fitted blur", "height"):
            for base in ("idw", "mean", "plane", "quadratic", "kriging", "height", "height_coarse"):
                if m == base:
                    continue
                for block in ((4, 4), (7, 8)):
                    lo, mid, hi = block_bootstrap(pl - maps[m], pl - maps[base], block)
                    boot.append({"folds": geo, "model": m, "baseline": base, "block_px": f"{block[0]}x{block[1]}",
                                 "gain": round(1 - rmse((pl - maps[m])[CORE]) / rmse((pl - maps[base])[CORE]), 3),
                                 "lo95": round(lo, 3), "hi95": round(hi, 3)})
    K.writecsv(out / "gain_intervals.csv", boot)
    res["error_correlation_length_um"] = {m: correlation_length(pl - oofs["4 column strips (first version)"][m]) for m in ("topography", "height", "mean")}

    # 6. controls
    ctrl, geo = [], "4 column strips (first version)"
    lab, guard = split(geo)
    score = lambda Q: {m: round(r2(Q.pl[CORE], Q.oof(m, lab, guard)[CORE]), 3) for m in ("mean", "height", "topography")}
    ctrl.append({"case": "true pair", **score(P)})
    for name, s in [("AFM flipped left-right", np.s_[:, ::-1]), ("AFM flipped up-down", np.s_[::-1]), ("AFM rotated 180", np.s_[::-1, ::-1])]:
        ctrl.append({"case": name, **score(Problem(topo[s], pl, feat[(slice(None), *s)] if isinstance(s, tuple) else feat[:, ::-1]))})
        print(ctrl[-1], flush=True)
    rr, yi, xi = raw[::-1], *np.indices(pl.shape)
    for turn in (95, 275):
        for oy in range(0, 90, 8):
            for ox in range(0, 90, 8):
                a = np.deg2rad(turn)
                x, y = xi - 19.5, yi - 10.5
                R, C = np.sin(a) * x + np.cos(a) * y + oy, np.cos(a) * x - np.sin(a) * y + ox
                if R.min() < 1 or C.min() < 1 or R.max() > 88 or C.max() > 88:
                    continue
                # true place of the region, from the first version's recovered crop (25, 30, 95 degrees)
                xt, yt = xi + 25 - 45, yi + 30 - 45
                b = np.deg2rad(95)
                Rt, Ct = np.sin(b) * xt + np.cos(b) * yt + 45, np.cos(b) * xt - np.sin(b) * yt + 45
                d = np.hypot(R[..., None] - Rt.ravel(), C[..., None] - Ct.ravel()).min(-1)
                overlap = float(np.mean(d < .75))
                if overlap > .25:
                    continue
                fake = ndi.map_coordinates(rr, [R, C], order=1)
                ctrl.append({"case": f"wrong place row {oy} col {ox} turn {turn} overlap {overlap:.2f}", **score(Problem(topo, fake, feat))})
                print(ctrl[-1], flush=True)
    K.writecsv(out / "controls.csv", ctrl)

    # 7. detail finer than the blur: how large, how visible to the optics, how much do equally good models agree on it
    q = P.register(CORE)[0]
    vm = K.valid(q)
    inside = (abs(K.X) < 8) & (abs(K.Y) < 3.5)
    hr = {m: K.fit_map(P.B[m], K.design(P.B[m], q, .6), pl, vm, ALPHA[m])[0] for m in ("height", "height_coarse", "topography", "afm", "hybrid")}
    hr["topography, blur 1.5 um"] = K.fit_map(P.B["topography@1.5"], K.design(P.B["topography@1.5"], q, .6), pl, vm, 4.0)[0]
    fine = {m: z - K.blur(z, .6) for m, z in hr.items()}
    res["fine_detail"] = {
        "sd_total_counts": {m: float(z[inside].std()) for m, z in hr.items()},
        "sd_finer_than_blur_counts": {m: float(z[inside].std()) for m, z in fine.items()},
        "sd_of_fine_part_seen_through_optics": {m: float(K.observe(z, q)[CORE].std()) for m, z in fine.items()},
        "correlation_of_fine_part_with_topography_model": {m: K.corr(z[inside], fine["topography"][inside]) for m, z in fine.items()},
        "correlation_of_optical_prediction_with_topography_model": {m: K.corr(K.observe(z, q)[CORE], K.observe(hr["topography"], q)[CORE]) for m, z in hr.items()},
        "optical_rmse_in_sample": {m: rmse((pl - K.observe(z, q))[CORE]) for m, z in hr.items()}}
    res["lifetime"] = lifetime_check(data, P, feat)
    (out / "checks.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    np.savez_compressed(out / "maps.npz", pl=pl, core=CORE, height_nm=K.flatten(topo) * 1e9, **{"hr_" + m: z for m, z in hr.items()},
                        **{"oof_" + m: oofs[geo][m] for m in ("mean", "height", "topography")}, nested=oofs[geo]["nested, the first version's 3 models"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results"))
    a = ap.parse_args()
    main(a.data, a.out)
