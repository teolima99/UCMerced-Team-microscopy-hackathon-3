"""The method as it is (same cores, same simulations, same score, same refusal limit) on the meteorite series. Nothing is retuned.
usage: python meteorite.py [PROCESSES]   needs sims/cand_*.npz (make_sims.py) and sims/meteorite.npz (meteorite_crops.py)

Which of the many images form "the series" is not given, so every run of up to 6 images about 0.2 Angstrom apart is tried and the best is kept:
this favours the method. Controls with a known answer pass through the same code: PTCDA (its core, perylene, is in the list) and TOAT (its core is not).
'Outline only': the best core again, with its simulated images blurred until no ring is left. If that scores as well, the rings were not recognised."""
import json
import sys
from multiprocessing import Pool

import numpy as np
from scipy import ndimage as ndi

import library as L
import match

CORES = list(L.CORES_CAL) + list(L.CORES_TEST)
GROUPS = list(L.GROUPS)


def windows(z, n=6, gap=0.15, span=1.5):
    """Index lists: start at any image, then the next ones at least `gap` higher, at most `n` images within `span` Angstrom."""
    out = []
    for s in range(len(z)):
        w = [s]
        for i in range(s + 1, len(z)):
            if len(w) < n and z[i] - z[w[-1]] >= gap - 1e-6 and z[i] - z[s] <= span + 1e-6: w.append(i)
        if len(w) >= min(4, n): out.append(w)
    return out


def load(name):
    if name == "PTCDA": a = np.load("sims/real_meas_ptcda.npy"); return a, None
    if name == "TOAT": a = np.load("sims/real_meas_toat.npy"); return a, np.array(json.load(open("results_real.json"))["TOAT-Cl-2Br dz"])
    i = next(i for i in INFO if i["name"] == name); return np.load("sims/meteorite.npz")[name], np.array(i["z"])


INFO = json.load(open("meteorite_series.json"))


def one(job):
    name, w, core, group, blur = job
    a, z = load(name); c = np.load(f"sims/cand_{core}.npz")[group]
    if blur: c = ndi.gaussian_filter(c, (0, blur / 0.2, blur / 0.2))
    dz = np.zeros(len(w)) if z is None else z[w] - z[w[0]]
    s, pose = match.score(a[w], dz, c, free_heights=z is None)
    return dict(name=name, window=w, core=core, group=group, blur=blur, score=s, pose=pose)


if __name__ == "__main__":
    none = json.load(open("results_none.json")); limit = none["core_missing"]["threshold"]; limit_group = none["threshold"]
    names = ["PTCDA", "TOAT"] + [i["name"] for i in INFO if i["run"]]
    W = {}
    for n in names:
        a, z = load(n); o = np.arange(len(a)) if z is None else np.argsort(z)
        W[n] = [list(range(s, min(s + 6, len(a)))) for s in range(0, len(a) - 3, 3)] if z is None else [[int(o[k]) for k in w] for w in windows(z[o])]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        rows = pool.map(one, [(n, w, c, "H", 0) for n in names for w in W[n] for c in CORES], chunksize=2)
        best = {n: max((r for r in rows if r["name"] == n), key=lambda r: r["score"]) for n in names}
        extra = pool.map(one, [(n, best[n]["window"], best[n]["core"], "H", 1.5) for n in names] + [(n, best[n]["window"], best[n]["core"], g, 0) for n in names for g in GROUPS], chunksize=2)
    res = dict(limit_core=limit, limit_group=limit_group, molecules=[])
    for n in names:
        b = best[n]; by = {}                                                   # every window votes: does the answer depend on the images chosen?
        for w in W[n]:
            r = max((r for r in rows if r["name"] == n and r["window"] == w), key=lambda r: r["score"]); by.setdefault(r["core"], []).append(round(r["score"], 3))
        rank = sorted(((c, max(r["score"] for r in rows if r["name"] == n and r["core"] == c)) for c in CORES), key=lambda x: -x[1])
        g = sorted(((r["group"], r["score"]) for r in extra if r["name"] == n and not r["blur"]), key=lambda x: -x[1])
        out = next(r["score"] for r in extra if r["name"] == n and r["blur"])
        res["molecules"].append(dict(name=n, windows=len(W[n]), best_core=b["core"], score=b["score"], window=b["window"], pose=b["pose"], ranking=rank, groups=g, outline_only=out,
                                     votes=by, refused=bool(b["score"] < limit), refused_group=bool(g[0][1] < limit_group)))
        print(f"{n:8s} windows {len(W[n]):2d} | best {b['core']:12s} {b['score']:.3f} second {rank[1][0]:12s} {rank[1][1]:.3f} | outline only {out:.3f} | {'REFUSED' if b['score'] < limit else 'named'} (limit {limit:.3f}) | "
              f"group {g[0][0]} {g[0][1]:.3f} {g[1][0]} {g[1][1]:.3f} | best core by window", {k: len(v) for k, v in by.items()}, flush=True)
    json.dump(res, open("results_meteorite.json", "w"), indent=1)
