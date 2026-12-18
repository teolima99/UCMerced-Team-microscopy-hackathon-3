"""Few experiments to reach a target colour: our planner against random choice and the usual optimisers.

    python search.py simulate [WORKERS]     our own simulated laboratories -> results/search.json   (NOT the organisers' twin)
    python search.py other_law [WORKERS]    laboratories with scattering dyes (Kubelka-Munk), with and without drifting light -> results/search_other_law.json
    python search.py same_start [WORKERS]   the Gaussian processes started with our four recipes, in all three kinds of laboratory -> results/search_same_start.json
    python search.py replay                 only real readings: find in one campaign the recipe whose colour was read on another day

A simulated laboratory is a set of dyes learned from ONE campaign: the mixing model of mixing.py plus a smooth random deviation from it (a
Gaussian process held to the real residuals), so no planner knows its law exactly. Readings carry the well-to-well error of the real reference wells.
The planners "with past data" start from the OTHER two campaigns only. A fourth kind, "no law", is a plain smooth interpolation of all the real
readings, without any mixing model; there the planners with past data have seen part of the truth.
"""
import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

from common import HERE, scoring
from mixing import PRIOR, WIDTH, fit, fit_km, predict, predict_km, readings, to_srgb

GRID = np.array([x for x in itertools.product(range(6), repeat=4) if sum(x) == 10], float)  # the 146 recipes of the robot
BUDGET = 24
FIRST = [int(np.argmin(abs(GRID - np.array(x)).sum(1))) for x in ([5, 0, 0, 5], [0, 5, 0, 5], [0, 0, 5, 5], [2, 2, 2, 4])]  # our start: each dye alone with water, then all together
R = readings()
X, Y = np.array([r["recipe"] for r in R], float), np.array([r["rgb"] for r in R])
C, TRIAL = np.array([r["campaign"] for r in R]), np.array([r["trial"] for r in R])
RATIOS = np.concatenate([Y[m] / np.median(Y[m], axis=0) for m in [(C == c) & (TRIAL == 0) for c in np.unique(C)]])  # reference wells


def lab(rgb):
    return scoring._lab(rgb)


def de(a, b):
    """CIEDE2000 for arrays: a (..., 3) against one colour b, with the organisers' formula."""
    a = np.atleast_2d(a)
    return np.array([scoring.delta_e(x, b) for x in a.reshape(-1, 3)]).reshape(a.shape[:-1])


def to_linear(v):
    v = np.clip(v, 0, 255) / 255
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def rbf(a, b, length):
    return np.exp(-((a[:, None, :3] - b[None, :, :3]) ** 2).sum(-1) / (2 * length ** 2))


class World:
    def __init__(self, campaign, seed, law="ours", drift=False):
        rng, m = np.random.default_rng([seed, 7]), (C == campaign) | (campaign == "no law")
        mean = (lambda x, t=fit(X[m], Y[m]): predict(t, x)) if campaign != "no law" else (lambda x: np.tile(Y.mean(0), (len(x), 1)))
        if law == "Kubelka-Munk":
            mean = lambda x, t=fit_km(X[m], Y[m]): predict_km(t, x)
        res, K = Y[m] - mean(X[m]), rbf(X[m], X[m], 2.0)
        sd = 9.0  # counts: size of the deviations from the model on recipes it has not seen
        G = np.linalg.solve(K + 0.15 * np.eye(m.sum()), rbf(X[m], GRID, 2.0)).T
        cov = rbf(GRID, GRID, 2.0) - G @ rbf(X[m], GRID, 2.0)
        L = np.linalg.cholesky(cov + 1e-6 * np.eye(len(GRID)))
        self.colour = np.clip(mean(GRID) + G @ res + sd * L @ rng.normal(size=(len(GRID), 3)), 0, 255)
        self.rng, self.count = rng, 0
        # Drift, in the size the raw photos of the real runs show (log light on the plastic: 0.1-0.4 from first to last photo), as if no filter were used
        r = np.random.default_rng([seed, 21])
        self.drift = (r.normal(0, 0.25) + r.normal(0, 0.08, 3)) * drift

    def read(self, i):
        v = self.colour[i] * RATIOS[self.rng.integers(len(RATIOS))]
        if self.drift.any():
            v = to_srgb(to_linear(v) * np.exp(self.drift * self.count / BUDGET))
        self.count += 1
        return np.clip(np.round(v), 0, 255)


# ------------------------------------------------------------------ planners: given what was read, the next recipe
def sobol(rng, n=6):
    from scipy.stats import qmc
    u = qmc.Sobol(3, seed=rng).random(n) * 5
    out = []
    for p in u:
        d = ((GRID[:, :3] - p) ** 2).sum(1)
        d[out] = 1e9
        out.append(int(np.argmin(d)))
    return out


def improvement(mean, sd, best):
    from scipy.stats import norm
    z = (best - mean) / sd
    return sd * (z * norm.cdf(z) + norm.pdf(z))


def gp_fit(Xa, y, prior_mean=0.0):
    """Length and noise by maximum likelihood on a small grid; returns mean and sd on the whole recipe grid."""
    best, s = None, y.std() + 1e-6
    v = (y - y.mean()) / s
    for length in (1.0, 1.5, 2.5, 4.0):
        for noise in (0.003, 0.03, 0.2):
            K = rbf(Xa, Xa, length) + noise * np.eye(len(Xa))
            S, ld = np.linalg.slogdet(K)
            a = np.linalg.solve(K, v)
            ll = -0.5 * v @ a - 0.5 * ld
            if best is None or ll > best[0]:
                k = rbf(GRID, Xa, length)
                best = (ll, k @ a, np.sqrt(np.maximum(1 - (k * np.linalg.solve(K, k.T).T).sum(1), 1e-6)))
    return best[1] * s + y.mean(), best[2] * s


def plan_random(st, rng):
    return int(rng.choice(np.setdiff1d(np.arange(len(GRID)), st["i"])))


def plan_local(st, rng):
    """Plain optimiser without a model: six Sobol points, then try the neighbours of the best recipe; a random one when all are tried."""
    if len(st["i"]) < 6:
        return st["start"][len(st["i"])]
    best = GRID[st["i"][int(np.argmin(st["e"]))]]
    near = [k for k in np.flatnonzero(abs(GRID - best).sum(1) == 2) if k not in st["i"]]
    return int(rng.choice(near)) if near else plan_random(st, rng)


def plan_bo(st, rng):
    """The organisers' published scheme (preprint, Algorithm 1), one recipe at a time: six Sobol points, then a Gaussian process on the colour distance."""
    if len(st["i"]) < len(st["start"]):
        return st["start"][len(st["i"])]
    e = np.array(st["e"])
    m, s = gp_fit(GRID[st["i"]], e)
    a = improvement(m, s, e.min())
    a[st["i"]] = -1
    return int(np.argmax(a))


def plan_bo_colour(st, rng):
    """Gaussian processes on the three colour channels, distance computed afterwards (Astudillo and Frazier 2019)."""
    past = st.get("past")
    if past is None and len(st["i"]) < len(st["start"]):
        return st["start"][len(st["i"])]
    x, y = GRID[st["i"]], np.array(st["y"]).reshape(-1, 3)
    if past is not None:
        x, y = np.r_[past[0], x], np.r_[past[1], y]
    g = [gp_fit(x, y[:, k]) for k in range(3)]
    draws = np.stack([m + s * rng.normal(size=(24, len(GRID))) for m, s in g], -1)
    d = fast_de(np.clip(draws, 0, 255), st["target"])
    if not st["i"]:
        return int(np.argmin(fast_de(np.clip(np.stack([m for m, _ in g], -1), 0, 255), st["target"])))
    a = np.maximum(min(st["e"]) - d, 0).mean(0)
    a[st["i"]] = -1
    return int(np.argmax(a))


def plan_bo_past(past):
    def plan(st, rng):
        st["past"] = past
        return plan_bo_colour(st, rng)
    return plan


def fast_de(a, b):
    """CIEDE2000, vectorised (checked against the organisers' function in the tests below)."""
    (l1, a1, b1), (l2, a2, b2) = np.moveaxis(lab(a), -1, 0), lab(b)
    cm = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(cm ** 7 / (cm ** 7 + 25.0 ** 7)))
    a1, a2 = (1 + g) * a1, (1 + g) * a2
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    dh = (h2 - h1 + 180) % 360 - 180
    dl, dc, dH = l2 - l1, c2 - c1, 2 * np.sqrt(c1 * c2) * np.sin(np.radians(dh / 2))
    lm, cp, tot = (l1 + l2) / 2, (c1 + c2) / 2, h1 + h2
    hm = np.where(abs(h1 - h2) <= 180, tot / 2, np.where(tot < 360, (tot + 360) / 2, (tot - 360) / 2))
    r = np.radians
    t = 1 - 0.17 * np.cos(r(hm - 30)) + 0.24 * np.cos(r(2 * hm)) + 0.32 * np.cos(r(3 * hm + 6)) - 0.2 * np.cos(r(4 * hm - 63))
    rt = -np.sin(r(60 * np.exp(-(((hm - 275) / 25) ** 2)))) * 2 * np.sqrt(cp ** 7 / (cp ** 7 + 25.0 ** 7))
    sl, sc, sh = 1 + 0.015 * (lm - 50) ** 2 / np.sqrt(20 + (lm - 50) ** 2), 1 + 0.045 * cp, 1 + 0.015 * cp * t
    return np.sqrt((dl / sl) ** 2 + (dc / sc) ** 2 + (dH / sh) ** 2 + rt * (dc / sc) * (dH / sh))


class Physical:
    """Several mixing models that all explain the readings (data and prior shaken by their errors), plus a smooth correction where we measured."""

    def __init__(self, known=None, members=8, noise=8.0):
        self.members, self.noise, self.known = members, noise, None
        if known is not None:
            Xk, Yk = known
            self.known = []
            for s in range(members):
                k = np.random.default_rng([s, 3]).integers(0, len(Xk), len(Xk))
                self.known.append(fit(Xk[k], Yk[k], seed=s, starts=2))

    def predictions(self, st):
        Xa, Ya = GRID[st["i"]], np.array(st["y"], float).reshape(-1, 3)
        out, first = [], "models" not in st
        if first:
            st["models"] = [None] * self.members
        for s in range(self.members):
            r = np.random.default_rng([s, 11])
            if self.known is not None:  # the dyes are known up to the day: 10 % in absorption, a few counts elsewhere
                prior, width = self.known[s], np.r_[0.1 * abs(self.known[s][:9]) + 0.03, np.full(9, 0.05), np.full(3, 0.01)]
                t = prior if not len(Xa) else fit(Xa, Ya + r.normal(0, self.noise / 2, (200, 3))[:len(Xa)], prior=prior, width=width, t0=prior, noise=self.noise, max_nfev=15)
            else:
                t0 = st["models"][s] if st["models"][s] is not None else np.r_[r.uniform(0.02, 1.5, 9), PRIOR[9:]]
                t = fit(Xa, Ya + r.normal(0, self.noise / 2, (200, 3))[:len(Xa)], t0=t0, noise=self.noise, max_nfev=25)
            st["models"][s] = t
            p = predict(t, GRID)
            if len(Xa):
                K = rbf(Xa, Xa, 1.5) + 0.25 * np.eye(len(Xa))
                p = p + rbf(GRID, Xa, 1.5) @ np.linalg.solve(K, Ya - p[st["i"]])
            out.append(np.clip(p, 0, 255))
        return np.array(out)

    def __call__(self, st, rng):
        if self.known is None and len(st["i"]) < len(FIRST):
            return FIRST[len(st["i"])]
        P = self.predictions(st)
        d = fast_de(P, st["target"])
        st["reach"] = d.mean(0).min()
        if not st["i"]:
            return int(np.argmin(d.mean(0)))
        a = np.maximum(min(st["e"]) - d, 0).mean(0) - 1e-3 * d.mean(0)
        a[st["i"]] = -1e9
        return int(np.argmax(a))


def campaign(world, target, planner, seed, budget=BUDGET, start=None):
    rng = np.random.default_rng([seed, 5])
    st = {"i": [], "y": [], "e": [], "target": target, "start": start or sobol(np.random.default_rng([seed, 9]))}
    for _ in range(budget):
        i = planner(st, rng)
        y = world.read(i)
        st["i"].append(i); st["y"].append(y); st["e"].append(float(fast_de(y, target)))
    return st


def job(a):
    camp, seed, law, drift = a
    w, rng = World(camp, seed, law, drift), np.random.default_rng([seed, 1])
    other = C != (camp if camp != "no law" else ("green", "orange", "blue")[seed % 3])
    planners = {"random": plan_random, "local search": plan_local, "GP on the distance (organisers' scheme)": plan_bo, "GP on the colour": plan_bo_colour,
                "GP on the colour, with past data": plan_bo_past((X[other], Y[other])),
                "ours": Physical(), "ours, with past data": Physical((X[other], Y[other]))}
    out = []
    for kind in ("made", "free") if law == "ours" else ("made",):
        for n in range(2):
            if kind == "made":  # a recipe of this laboratory, read once in its own reference well
                k = int(rng.integers(len(GRID)))
                target = w.read(k)  # before any drift: the first reading
            else:  # any colour between black and white: many cannot be made
                target = rng.uniform(10, 245, 3).round()
            best = fast_de(w.colour, target)
            for name, p in planners.items():
                st = campaign(World(camp, seed, law, drift), target, p, 100 * seed + n)
                true = fast_de(w.colour[st["i"]], target)
                pick = [int(np.argmin(st["e"][:m])) for m in range(1, BUDGET + 1)]  # the recipe handed over: best reading so far
                out.append(dict(kind=kind, law=law, drift=drift, campaign=camp, seed=seed, target=target.tolist(), planner=name, read=np.minimum.accumulate(st["e"]).round(3).tolist(),
                                true=true[pick].round(3).tolist(), floor=round(float(best.min()), 3), recipes=GRID[st["i"]].astype(int).tolist(), reach=float(st.get("reach", np.nan))))
    return out


def same_start(a):
    """The same laboratories and targets as job(): is our lead only the choice of the first recipes? Trials to come within 2 of the best recipe (99: never)."""
    camp, seed, law, drift = a
    w, rng, out = World(camp, seed, law, drift), np.random.default_rng([seed, 1]), []
    for n in range(2):
        k = int(rng.integers(len(GRID)))
        target = w.read(k)
        best = fast_de(w.colour, target).min()
        for name, plan, start in (("GP on the colour, six spread points", plan_bo_colour, None), ("GP on the colour, our four recipes", plan_bo_colour, FIRST),
                                  ("GP on the distance, six spread points", plan_bo, None), ("GP on the distance, our four recipes", plan_bo, FIRST), ("ours", Physical(), None)):
            st = campaign(World(camp, seed, law, drift), target, plan, 100 * seed + n, start=start)
            near = fast_de(w.colour[st["i"]], target)[[int(np.argmin(st["e"][:m])) for m in range(1, BUDGET + 1)]] - best <= 2
            out.append(dict(law=law, drift=drift, campaign=camp, seed=seed, target=n, planner=name, trials=int(np.argmax(near)) + 1 if near.any() else 99))
    return out


def replay():
    """Real readings only. Target: a recipe's colour in campaign A. Pool: the trials of campaign B, which holds the same recipe. How many readings until it is tried?"""
    out = []
    for a in np.unique(C):
        for b in np.unique(C):
            if a == b:
                continue
            pool = np.flatnonzero((C == b) & (TRIAL > 0))
            made = {tuple(X[k]): k for k in pool}
            for x in {tuple(v) for v in X[C == a]}:
                if x in made:
                    target = np.median(Y[(C == a) & (X == x).all(1)], axis=0)
                    out.append((f"{a} -> {b}", x, target, pool, made[x]))
    for c in np.unique(C):  # the campaign's own target recipe, made again
        pool = np.flatnonzero((C == c) & (TRIAL > 0))
        k = [k for k in pool if tuple(X[k]) == tuple(X[(C == c) & (TRIAL == 0)][0])]
        out.append((f"{c}, its own target", tuple(X[k[0]]), np.median(Y[(C == c) & (TRIAL == 0)], axis=0), pool, k[0]))
    rows = []
    for name, x, target, pool, goal in out:
        camp = C[pool[0]]
        known = (C != camp) & ~(X == x).all(1)  # neither this campaign nor this recipe has been seen
        phys = Physical((X[known], Y[known]))
        where = [int(np.flatnonzero((GRID == X[k]).all(1))[0]) for k in pool]
        P = phys.predictions({"i": [], "y": []})
        d = fast_de(P, target).mean(0)[where]
        e = fast_de(Y[pool], target)
        plain = np.stack([gp_fit(X[known], Y[known][:, k])[0] for k in range(3)], -1)  # the same past data, without the mixing model
        rank_gp = list(np.argsort(fast_de(np.clip(plain, 0, 255), target)[where])).index(list(pool).index(goal)) + 1
        order = list(np.argsort(d))
        full = fast_de(P, target).mean(0)
        rank_all = int((full < full[int(np.flatnonzero((GRID == np.array(x)).all(1))[0])]).sum()) + 1
        rows.append(dict(case=name, recipe=[int(v) for v in x], pool=len(pool), rank_without_any_trial=order.index(list(pool).index(goal)) + 1, rank_among_146=rank_all, rank_without_mixing_model=rank_gp, distance_of_first_choice=round(float(e[order[0]]), 2),
                         distance_of_same_recipe=round(float(fast_de(Y[goal], target)), 2), best_in_pool=round(float(e.min()), 2), random_pick=round(float(np.median(e)), 2),
                         trial_of_the_organisers=int(TRIAL[goal]) if "own" in name else None))
    return rows


if __name__ == "__main__":
    q = np.random.default_rng(0).uniform(0, 255, (200, 2, 3))
    assert np.allclose([float(fast_de(a, b)) for a, b in q], [scoring.delta_e(a, b) for a, b in q], atol=1e-6)
    if sys.argv[1] == "replay":
        rows = replay()
        for r in rows[-3:]:
            print(r)
        first, plain = [np.array([r[k] for r in rows]) for k in ("rank_without_any_trial", "rank_without_mixing_model")]
        print(f"without the mixing model: first choice in {(plain == 1).sum()}, among the first two in {(plain <= 2).sum()}")
        print(f"{len(rows)} searches: the same recipe is the first choice in {(first == 1).sum()}, among the first two in {(first <= 2).sum()}; in the list of all 146 its median place is {np.median([r['rank_among_146'] for r in rows]):.0f}; "
              f"median distance of the first choice {np.median([r['distance_of_first_choice'] for r in rows]):.2f}, of the same recipe {np.median([r['distance_of_same_recipe'] for r in rows]):.2f}, of a random pick {np.median([r['random_pick'] for r in rows]):.1f}")
        json.dump(rows, open(os.path.join(HERE, "results", "replay.json"), "w"), indent=1)
    elif sys.argv[1] == "same_start":
        kinds = [("ours", False), ("Kubelka-Munk", False), ("Kubelka-Munk", True)]
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as pool:
            out = sum(pool.imap(same_start, [(c, s, *k) for k in kinds for s in range(12) for c in ("green", "orange", "blue")]), [])
        table = {}
        for k in kinds:
            t = {}
            for r in out:
                if (r["law"], r["drift"]) == k:
                    t.setdefault(r["planner"], []).append(r["trials"])
            t = {p: np.array(v) for p, v in t.items()}
            table[f"{k[0]}{', drifting light' * k[1]}"] = {p: dict(searches=len(v), median=float(np.median(v)), found=round(float((v < 99).mean()), 2), ours_faster=int((t["ours"] < v).sum()), ours_slower=int((t["ours"] > v).sum())) for p, v in t.items()}
        print(json.dumps(table, indent=1))
        json.dump({"table": table, "runs": out}, open(os.path.join(HERE, "results", "search_same_start.json"), "w"))
    else:
        seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 12
        if sys.argv[1] == "simulate":
            name, jobs = "search.json", [(c, s, "ours", False) for s in range(seeds) for c in ("green", "orange", "blue", "no law")]
        else:
            name, jobs = "search_other_law.json", [(c, s, "Kubelka-Munk", d) for s in range(seeds) for c in ("green", "orange", "blue") for d in (False, True)]
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as pool:
            out = sum(pool.imap_unordered(job, jobs), [])
        json.dump(out, open(os.path.join(HERE, "results", name), "w"))
