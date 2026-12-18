"""Is the negative result caused by a mistake of ours? Five checks, after all the other scripts. Writes results_checks.json.
usage: python bug_checks.py [PROCESSES]
1 image size   measured images made smaller or larger by a factor: does the answer change? (PTCDA with its true structure; the meteorite series)
2 outline test does it accept a RIGHT answer on measured images? (true structure of PTCDA and TOAT against their own blurred outline)
3 core step    simulated PTCDA, where the simulation is perfect by construction: is its core, perylene, found among the bare cores?
4 contrast     PTCDA with its grey scale reversed must score worse
5 tip range    TOAT with simulations that come 1 Angstrom closer than in the main run"""
import json
import sys
from multiprocessing import Pool

import numpy as np
from scipy import ndimage as ndi

import afm
import library as L
import match
from make_sims import N_H, STEP
from meteorite import CORES, INFO, load

SIZES = (0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1)


def resize(a, s):
    """Enlarge (s > 1) or shrink the content of each image around its centre."""
    n = a.shape[-1]; g = (np.arange(n) - (n - 1) / 2) / s + (n - 1) / 2; yy, xx = np.meshgrid(g, g, indexing="ij")
    return np.array([ndi.map_coordinates(i, [yy, xx], order=1, mode="nearest") for i in a], np.float32)


def outline(c): return ndi.gaussian_filter(c, (0, 7.5, 7.5))          # the same blur as in meteorite.py


def one(job):
    key, a, dz, c = job
    return key, match.score(a, np.zeros(len(a)) if dz is None else dz, c, free_heights=dz is None)[0]


def simulate(smiles): return afm.simulate(*afm.geometry(smiles))[0]


if __name__ == "__main__":
    core = {c: np.load(f"sims/cand_{c}.npz")["H"] for c in CORES}; jobs = []
    ptcda = simulate(L.PTCDA_CANDIDATES["PTCDA (anhydride)"]); P, _ = load("PTCDA"); T, Tdz = load("TOAT")
    for s in SIZES:
        for part, w in (("first 6 images", range(6)), ("all 15 images", range(15))):
            a = resize(P[list(w)], s)
            for n, c in [("true", ptcda), ("true, outline", outline(ptcda))] + list(core.items()): jobs.append((("PTCDA", part, s, n), a, None, c))
    for n, c in core.items(): jobs.append((("PTCDA reversed", "first 6 images", 1.0, n), -P[:6], None, c))
    for rep in range(8):
        r = np.random.default_rng([rep, 104]); g = afm.geometry(L.PTCDA_CANDIDATES["PTCDA (anhydride)"], tilt_deg=r.uniform(-2, 2, 2), rot_deg=r.uniform(0, 360))
        st, h = afm.simulate(*g, k_lat=float(r.uniform(.16, .4)), q_scale=float(r.uniform(0, 2)), amp_steps=int(r.choice([6, 10, 14])))
        a = ndi.gaussian_filter(st[int(np.argmin(abs(h - r.uniform(6.3, 6.9)))) - STEP * np.arange(N_H)], (0, 1.75, 1.75)); a = (a + .08 * a.std((1, 2), keepdims=True) * r.standard_normal(a.shape)).astype(np.float32)
        for n, c in [("true", ptcda)] + list(core.items()): jobs.append((("PTCDA simulated", rep, 1.0, n), a, None, c))
    M = [m for m in json.load(open("results_meteorite.json"))["molecules"] if m["name"] not in ("PTCDA", "TOAT")]; limit = json.load(open("results_meteorite.json"))["limit_core"]
    for m in M:
        a, z = load(m["name"]); w = m["window"]
        for s in SIZES:
            for n, c in core.items(): jobs.append((("meteorite", m["name"], s, n), resize(a[w], s), z[w] - z[w[0]], c))
    c = simulate(L.TOAT_CANDIDATES["Br Br Cl"]); jobs += [(("TOAT", "main range", 1.0, "true"), T, Tdz, c), (("TOAT", "main range", 1.0, "true, outline"), T, Tdz, outline(c))]
    afm.Z_CLOSE -= 1.0
    for g in L.TOAT_CANDIDATES: jobs.append((("TOAT", "1 A closer", 1.0, g), T, Tdz, simulate(L.TOAT_CANDIDATES[g])))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        R = dict(pool.map(one, jobs, chunksize=4))
        best = {(m["name"], s): max(CORES, key=lambda n: R["meteorite", m["name"], s, n]) for m in M for s in SIZES}
        out = dict(pool.map(one, [((m["name"], s), resize(load(m["name"])[0][m["window"]], s), load(m["name"])[1][m["window"]] - load(m["name"])[1][m["window"][0]], outline(core[best[m["name"], s]])) for m in M for s in SIZES], chunksize=4))
    top = lambda a, b, s: max(((n, round(R[a, b, s, n], 3)) for n in CORES), key=lambda x: x[1])
    res = dict(
        ptcda={part: {str(s): dict(true=round(R["PTCDA", part, s, "true"], 3), true_outline=round(R["PTCDA", part, s, "true, outline"], 3), best_core=top("PTCDA", part, s), perylene=round(R["PTCDA", part, s, "perylene"], 3)) for s in SIZES} for part in ("first 6 images", "all 15 images")},
        ptcda_reversed=top("PTCDA reversed", "first 6 images", 1.0),
        ptcda_simulated=[dict(best_core=top("PTCDA simulated", r, 1.0), true=round(R["PTCDA simulated", r, 1.0, "true"], 3)) for r in range(8)],
        toat_main=[round(R["TOAT", "main range", 1.0, n], 3) for n in ("true", "true, outline")], toat_closer={g: round(R["TOAT", "1 A closer", 1.0, g], 3) for g in L.TOAT_CANDIDATES},
        meteorite={str(s): {m["name"]: [best[m["name"], s], round(R["meteorite", m["name"], s, best[m["name"], s]], 3), round(out[m["name"], s], 3)] for m in M} for s in SIZES})
    res["meteorite_named"] = {s: [f"{n} {v[0]} {v[1]} (outline {v[2]})" for n, v in d.items() if v[1] >= limit] for s, d in res["meteorite"].items()}
    json.dump(res, open("results_checks.json", "w"), indent=1)
    for k in res:
        if k != "meteorite": print(k, json.dumps(res[k], indent=1))
