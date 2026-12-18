"""Sampling policies at a fixed TIME budget. Physics, measurement and Bayesian update are the first version's (first_version/reconstruct.py).

Online policies (the first version's): adaptive, spacefill, random, hybrid, focused.
Added here:
  noncurrent   adaptive without the tunnelling-current term. In a linear Gaussian model the uncertainty does not depend on the
               measured frequency shifts, so this policy never reacts to the data: it is a plan made in advance.
  ordered      the space-filling points, visited from the highest plane to the lowest, as many as fit in the time.
  planned      the points of the uncertainty criterion (without travel cost), visited in the same order.
"""
import numpy as np

from surfaces import ROOT  # noqa: F401  (sets the import path)
from reconstruct import Acquisition, EnergyBasis, Posterior, choose_anchors, grid, make_candidates

NOISE = dict(noise_f=.12, noise_phase=.001, noise_amp=.04, noise_log_i=.025, model_sigma=.28)  # the first version's values for CoPc
FIRST_SCHEDULE = ((.07, -3), (.14, 5), (.25, 3), (.43, 2), (.53, 1), (.77, 0))                # (end of the share, plane)
LOW_SCHEDULE = ((.17, 2), (.42, 1), (.77, 0))
TRIPLET = 2 * .014


def scaled_xyz(cand, basis):
    s = cand.copy()
    s[:, :2] = (s[:, :2] - basis.bounds[:2, 0]) / np.diff(basis.bounds[:2], axis=1).ravel()
    s[:, 2] = np.log1p(cand[:, 2] - basis.bounds[2, 0]) / np.log1p(np.ptp(basis.bounds[2]))
    return s


def importance(basis, bounds, near_weight):
    """Which energies the criterion cares about: total, apex and bulk near the surface; optionally the near frequency shift."""
    z0, z1 = bounds["z"]
    t, _ = grid(bounds, 11, np.array([z0, z0 + .5, z0 + 1.3, min(z1, z0 + 4)]))
    rows = [basis.energy(t, c) for c in ("total", "apex", "bulk")]
    W = sum((r.T @ r) / np.sum(r * r) for r in rows) / 3
    if near_weight:
        n, _ = grid(bounds, 11, np.array([z0, z0 + .35, z0 + .8]))
        F = basis.frequency(n)
        W = (1 - near_weight) * W + near_weight * (F.T @ F) / np.sum(F * F)
    return W


class Criterion:
    """Expected drop of the weighted energy variance for every candidate, kept up to date after each measurement."""
    def __init__(self, H, W, noise):
        self.H, self.W, self.s2 = H, W, noise ** 2
        self.V = H.copy()                                     # H C, with C = 1 at the start
        self.num = np.einsum("ij,ij->i", H @ W, H)
        self.var = np.einsum("ij,ij->i", H, H)

    def reduction(self):
        return self.num / (self.var + self.s2)

    def update(self, cx, v):                                  # C <- C - cx cx' / v
        a = self.H @ cx
        Wb = self.W @ cx
        self.num += -2 * a * (self.V @ Wb) / v + a ** 2 * (cx @ Wb) / v ** 2
        self.V -= np.outer(a, cx) / v
        self.var -= a ** 2 / v


def path_time(z, z_start, tau):
    d = np.abs(np.diff(np.r_[z_start, z]))
    return float(np.sum(np.clip(tau * np.log(np.maximum(d, .08) / .08), .034, .15) + TRIPLET))


def plan(order, cand, z_start, tau, T):
    """Longest prefix of `order` that fits in T once its points are visited from high to low."""
    def visit(n):
        ids = np.array(order[:n])
        return ids[np.lexsort((cand[ids, 0], -cand[ids, 2]))]
    lo, hi = 1, len(order)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if path_time(cand[visit(mid), 2], z_start, tau) <= T else (lo, mid - 1)
    return list(visit(lo))


def run(sim, policy, T=None, seed=0, centers=6, nxy=17, k=1800., focus=.77, near_weight=.45, schedule=FIRST_SCHEDULE,
        noise=NOISE, xy_overhead=0., max_targets=2000, reserve=0):
    """Measure until the simulated time reaches T seconds. `xy_overhead` is added to every target in the budget only (TipVoxel
    moves in x and y for free). Returns the basis and the acquisition; posteriors at any earlier time follow from `posterior_at`."""
    bounds, md = sim.get_bounds(), sim.get_metadata()
    basis = EnergyBasis(bounds, md["resonance_frequency"], md["oscillation_amplitude"], k, centers)
    rng = np.random.default_rng(seed)
    acq = Acquisition(sim, basis, seed=seed + 300, **noise)
    tau = acq.settings.z_settling_tau_s
    cand, zs = make_candidates(bounds, nxy)
    H = basis.frequency(cand)
    S = scaled_xyz(cand, basis)
    anchors = choose_anchors(cand, zs, bounds, rng)
    free = np.ones(len(cand), bool)
    if reserve:
        free[rng.choice(np.setdiff1d(np.arange(len(cand)), anchors), reserve, replace=False)] = False
    start = np.array([np.mean(bounds["x"]), np.mean(bounds["y"]), bounds["z"][1]])
    noise2 = np.hypot(noise["model_sigma"], noise["noise_f"])
    dist = np.full(len(cand), np.inf)
    post = Posterior(basis.n)
    crit = None
    if policy in ("adaptive", "noncurrent", "hybrid", "focused", "planned"):
        crit = Criterion(H, importance(basis, bounds, near_weight if policy == "focused" else 0.), noise2)

    route = None
    if policy in ("ordered", "planned"):
        order = list(anchors)
        free[order] = False
        for j in order:
            dist = np.minimum(dist, np.sum((S - S[j]) ** 2, axis=1))
        P = Posterior(basis.n)
        def absorb(j):
            cx = P.C @ H[j]
            v = float(H[j] @ cx + noise2 ** 2)
            P.C -= np.outer(cx, cx) / v
            crit.update(cx, v)
        if crit:
            for j in order:
                absorb(j)
        n_max = min(int(T / (.034 + TRIPLET + xy_overhead)) + 1, int(free.sum()))
        while len(order) < n_max:
            score = np.where(free, crit.reduction() if crit else dist, -np.inf)
            j = int(np.argmax(score))
            free[j] = False
            order.append(j)
            if crit:
                absorb(j)
            else:
                dist = np.minimum(dist, np.sum((S - S[j]) ** 2, axis=1))
        route = plan(order, cand, start[2], tau, T)

    nc = len(basis.centers)
    def current_features(p):
        lat, _ = basis.lateral(p)
        z = p[:, 2] - basis.bounds[2, 0]
        return np.c_[3 * lat, np.ones(len(p)) * 3, z * .5, np.log1p(np.maximum(z, 0.))]
    Ic, Ipost = current_features(cand), Posterior(nc + 3)

    acq.start(start)
    t_anchor, chosen, i = None, [], 0
    while i < max_targets:
        used = sim.elapsed_time_s + i * xy_overhead
        if route is not None:
            if i == len(route):
                break
            j = route[i]
        elif i < len(anchors):
            j = anchors[i]
        else:
            t_anchor = used if t_anchor is None else t_anchor
            progress = (used - t_anchor) / (T - t_anchor) if T else 0.
            low = None
            if policy == "focused" and progress < focus:
                plane = next((q for end, q in schedule if progress < end * focus / .77), schedule[-1][1])
                low = np.flatnonzero(np.isclose(cand[:, 2], zs[plane]) & free)
            if low is not None and len(low):
                prior = [c for c in chosen if np.isclose(cand[c, 2], cand[low[0], 2])]
                if prior:
                    d = ((S[low][:, None, :2] - S[prior][None, :, :2]) ** 2).sum(2).min(1)
                    j = int(low[np.argmax(d)])
                else:
                    j = int(low[np.argmax(crit.var[low])])
            elif policy in ("adaptive", "noncurrent", "focused") or (policy == "hybrid" and i % 3):
                contrast = 0.
                if policy != "noncurrent":
                    pred = (Ic @ Ipost.mu).reshape(-1, len(zs))          # candidates are stored with z running fastest
                    contrast = np.minimum(np.abs(pred - np.median(pred, axis=0)) / 1.2, 1).ravel()
                score = crit.reduction() * (1 + .35 * contrast) / (acq.movement_time(cand[:, 2]) + TRIPLET + xy_overhead)
                j = int(np.argmax(np.where(free, score, -np.inf)))
            elif policy in ("spacefill", "hybrid"):
                j = int(np.argmax(np.where(free, dist, -np.inf)))
            elif policy == "random":
                j = int(rng.choice(np.flatnonzero(free)))
            else:
                raise ValueError(policy)
        if T and used + float(acq.movement_time(cand[j, 2])) + TRIPLET + xy_overhead > T + 1e-6:
            break
        free[j] = False
        chosen.append(j)
        dist = np.minimum(dist, np.sum((S - S[j]) ** 2, axis=1))
        o = acq.target(cand[j])
        i += 1
        if not o["valid"]:
            continue
        cx = post.C @ o["row"]
        v = float(o["row"] @ cx + o["sigma_hz"] ** 2)
        post.update(o["row"], o["corrected_df_hz"], o["sigma_hz"])
        if crit and route is None:
            crit.update(cx, v)
        if abs(o["current_na"]) > 1e-16:                      # the CoPc map holds exact zeros far from the surface
            p = np.array([[o["estimate_x_a"], o["estimate_y_a"], o["estimate_z_a"]]])
            Ipost.update(current_features(p)[0], np.log(abs(o["current_na"])), .18)
    return basis, acq


def posterior_at(basis, acq, t=np.inf, xy_overhead=0.):
    """Posterior from the valid targets finished by time t, and their number."""
    obs = [o for i, o in enumerate(acq.obs) if o["valid"] and o["t_s"] + (i + 1) * xy_overhead <= t + 1e-6]
    X, y, s = np.array([o["row"] for o in obs]), np.array([o["corrected_df_hz"] for o in obs]), np.array([o["sigma_hz"] for o in obs])
    post = Posterior(basis.n)
    A = X / s[:, None]
    post.C = np.linalg.inv(np.eye(basis.n) + A.T @ A)
    post.mu = post.C @ (A.T @ (y / s))
    return post, len(obs)
