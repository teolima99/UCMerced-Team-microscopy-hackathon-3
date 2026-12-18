"""How the dyes combine. Beer-Lambert in the camera's own three bands, then the camera's colour matrix; Kubelka-Munk for comparison.

    python mixing.py          reads every recipe through our filter, compares the models on recipes left out -> results/mixing.json, readings.json
"""
import json
import os
import zlib

import numpy as np
from scipy.optimize import least_squares

from common import HERE, INDEX, KIT, PHOTOS, WELLS, our_filter, photo, scoring

READINGS = os.path.join(HERE, "results", "readings.json")


def readings(correct=None):
    """One reading per well: recipe, colour after our filter (or another one), at the moment the trial was photographed."""
    if correct is None and os.path.exists(READINGS):
        return json.load(open(READINGS))
    ours, out = correct is None, []
    correct = correct or our_filter().correct
    for p in PHOTOS:
        if not p["file"].endswith("frame-05.jpg") or not p["set"].startswith("production") or "final" in p["id"]:
            continue
        wells = list(p["liquids"]) if "reference" in p["id"] else [p["id"][-2:]]
        im = correct(photo(p), {"wells": p["wells"], "radius": {w: p["radius"] for w in WELLS}, "plastic": INDEX["plastic_rgb"]})
        im = im[0] if isinstance(im, tuple) else im
        rgb = scoring.read_wells(im, p["wells"], p["radius"])
        for w in wells:
            liquid = INDEX["liquids"][p["liquids"][w]]
            out.append({"campaign": p["set"][11:], "trial": liquid.get("trial", 0), "well": w, "recipe": liquid["recipe"], "rgb": [float(v) for v in rgb[w]]})
    if ours:
        json.dump(out, open(READINGS, "w"))
    return out


def to_srgb(l):
    l = np.where(l > 1e-3, l, 1e-3 * np.exp(np.clip(l / 1e-3 - 1, -30, 0)))  # smooth near zero, where the camera clips
    return 255 * np.where(l <= 0.0031308, 12.92 * l, 1.055 * l ** (1 / 2.4) - 0.055)


def predict(t, X, kind="matrix"):
    """t: 9 absorptions per part (bands x red, yellow, blue dye), 9 matrix entries, 3 offsets. X: recipes, water is the 4th column."""
    band = np.exp(-np.asarray(X, float)[:, :3] @ np.abs(t[:9]).reshape(3, 3).T)
    if kind == "matrix":
        y = band @ t[9:18].reshape(3, 3).T + t[18:21]
    else:  # each colour channel is its own band: gain (and offset)
        y = band * t[[9, 13, 17]] + (t[18:21] if kind == "offset" else 0)
    return np.clip(to_srgb(y), 0, 255)


# What we assume before seeing data: the camera's matrix mixes neighbouring bands by about 10 %, offsets are small, a part of dye absorbs 0-3.
PRIOR = np.r_[np.zeros(9), (np.eye(3) * 0.95).ravel(), np.zeros(3)]
WIDTH = np.r_[np.full(9, 3.0), np.full(9, 0.1), np.full(3, 0.02)]


def fit(X, Y, kind="matrix", starts=4, seed=0, prior=PRIOR, width=WIDTH, t0=None, noise=8.0, max_nfev=200):
    """Least squares with the prior; t0 starts from known parameters instead of random ones."""
    best = None
    for s in range(1 if t0 is not None else starts):
        r = np.random.default_rng([seed, s])
        start = t0 if t0 is not None else np.r_[r.uniform(0.02, 1.2, 9), PRIOR[9:]]
        q = least_squares(lambda t: np.r_[((predict(t, X, kind) - Y) / noise).ravel(), (t - prior) / width], start, max_nfev=max_nfev)
        if best is None or q.cost < best.cost:
            best = q
    return best.x


def predict_km(t, X):
    """Kubelka-Munk: the dyes absorb AND scatter, over the white bottom of the well. t: 9 absorptions, 9 scatterings per part, 3 gains. Without scattering it is Beer-Lambert."""
    c, bottom = np.asarray(X, float)[:, :3], 0.9
    K, S = c @ np.abs(t[:9]).reshape(3, 3).T, c @ np.abs(t[9:18]).reshape(3, 3).T + 1e-4
    a = 1 + K / S
    b = np.sqrt(a ** 2 - 1 + 1e-9)
    coth = 1 / np.tanh(np.clip(b * S, 1e-6, 50))
    return np.clip(to_srgb(t[18:21] * (1 - bottom * (a - b * coth)) / (a - bottom + b * coth)), 0, 255)


def fit_km(X, Y, starts=6, noise=8.0):
    prior, width, best = np.r_[np.zeros(18), np.ones(3)], np.r_[np.full(9, 3.0), np.full(9, 1.0), np.full(3, 0.1)], None
    for s in range(starts):
        r = np.random.default_rng([17, s])
        q = least_squares(lambda t: np.r_[((predict_km(t, X) - Y) / noise).ravel(), (t - prior) / width], np.r_[r.uniform(0.02, 0.6, 9), r.uniform(0.005, 0.1, 9), np.ones(3)], max_nfev=200)
        if best is None or q.cost < best.cost:
            best = q
    return best.x


def linear_rgb(Xa, Ya, Xb):
    A = np.linalg.lstsq(np.asarray(Xa, float), Ya, rcond=None)[0]
    return np.clip(np.asarray(Xb, float) @ A, 0, 255)


def gp(Xa, Ya, Xb, length=2.5, noise=0.05):
    k = lambda a, b: np.exp(-((a[:, None, :3] - b[None, :, :3]) ** 2).sum(-1) / (2 * length ** 2))
    m = Ya.mean(0)
    return np.clip(m + k(Xb, Xa) @ np.linalg.solve(k(Xa, Xa) + noise * np.eye(len(Xa)), Ya - m), 0, 255)


def errors(P, Y):
    return np.array([scoring.delta_e(a, b) for a, b in zip(P, Y)])


if __name__ == "__main__":
    R = readings()
    X, Y, C = np.array([r["recipe"] for r in R], float), np.array([r["rgb"] for r in R]), np.array([r["campaign"] for r in R])
    fold = np.array([zlib.crc32(bytes(int(v) for v in x)) % 10 for x in X])  # all wells of one recipe are left out together
    trials = np.array([r["trial"] > 0 for r in R])
    methods = {"mean of the pure colours (linear in RGB)": lambda a: linear_rgb(X[a], Y[a], X[~a]),
               "Beer-Lambert, one band per colour channel": lambda a: predict(fit(X[a], Y[a], "plain"), X[~a], "plain"),
               "same, with an offset": lambda a: predict(fit(X[a], Y[a], "offset"), X[~a], "offset"),
               "Beer-Lambert, then the camera's colour matrix": lambda a: predict(fit(X[a], Y[a]), X[~a]),
               "Kubelka-Munk (dyes that also scatter)": lambda a: predict_km(fit_km(X[a], Y[a]), X[~a]),
               "Gaussian process, no physics": lambda a: gp(X[a], Y[a], X[~a])}
    out = {"recipes": len({tuple(x) for x in X}), "readings": len(X), "left_out_recipes": {}, "left_out_campaign": {}}
    for split, groups in (("left_out_recipes", fold), ("left_out_campaign", C)):
        for name, m in methods.items():
            P = np.zeros_like(Y)
            for g in np.unique(groups):
                P[groups == g] = m(groups != g)
            e = errors(P, Y)[trials]
            out[split][name] = {"median": round(float(np.median(e)), 2), "p90": round(float(np.percentile(e, 90)), 2)}
            print(split, name, out[split][name], flush=True)
    t = fit(X, Y, starts=8)
    out["absorption_per_part (rows: red, green, blue band; columns: red, yellow, blue dye)"] = np.abs(t[:9]).reshape(3, 3).round(2).tolist()
    out["camera_matrix"] = t[9:18].reshape(3, 3).round(2).tolist()
    e = errors(predict(t, X), Y)
    out["worst"] = [{**R[i], "model": predict(t, X[i:i + 1])[0].round().tolist(), "dE": round(float(e[i]), 1)} for i in np.argsort(-e)[:6]]
    same = {}
    for x, y, c, tr in zip(X, Y, C, trials):
        if tr:
            same.setdefault(tuple(int(v) for v in x), []).append((c, y))
    out["same_recipe_on_another_day"] = {str(k): round(scoring.delta_e(v[0][1], v[1][1]), 2) for k, v in same.items() if len(v) > 1}
    out["the same with other filters"] = {}
    for name, path in (("camera as it is", "examples/camera_as_is.py"), ("starter", "starter_filter.py"), ("ours", None)):
        Z = np.array([r["rgb"] for r in (readings(scoring.load_filter(os.path.join(KIT, path))) if path else R)])
        P = np.zeros_like(Z)
        for g in np.unique(C):
            P[C == g] = predict(fit(X[C != g], Z[C != g]), X[C == g])
        twins = [scoring.delta_e(Z[i], Z[j]) for i in np.flatnonzero(trials) for j in np.flatnonzero(trials) if i < j and (X[i] == X[j]).all()]
        out["the same with other filters"][name] = {"left out campaign, median": round(float(np.median(errors(P, Z)[trials])), 2), "same recipe on another day, median": round(float(np.median(twins)), 2), "pairs": len(twins)}
        print(name, out["the same with other filters"][name])
    json.dump(out, open(os.path.join(HERE, "results", "mixing.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k[0] not in "l"}, indent=0)[:2500])
