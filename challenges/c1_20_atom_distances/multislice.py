"""Multislice (abTEM) HAADF images of layered crystals seen along [100], 10-50 nm thick, all thicknesses from one run.
A crystal = columns (element, x, y, depth) in a periodic cell. `organisers` is the crystal of the challenge, from its labels; `vary` draws another one."""
import time, warnings; warnings.filterwarnings("ignore")
import numpy as np
A, B, NS = 3.979840, 6.893285, (50, 100, 150, 202, 252); REF = (9.078920, 1.845935, 1.845935, 3.195889, 3.195889)      # packet height; In below / above the middle Se; outer Se below / above


def layers(c):
    P, ib, it, ob, ot = c; return [("Se", 1, -ob), ("In", 2, -ib), ("Se", 0, 0.), ("In", 1, it), ("Se", 2, ot)]


def columns(cs, nx=3, move=None):
    """Three packets, each with its own five numbers. Returns element, x, y (Angstrom), depth, site (0 In, 1 outer Se, 2 middle Se), layer 1-5, cell."""
    e, x, y, d, l = [], [], [], [], []; y0 = 0.
    for q, c in enumerate(cs):
        for m, (el, k, h) in enumerate(layers(c)):
            for i in range(2 * nx): j = i / 2 + (k + 2 * q) / 3; e.append(el); x.append(j * B); y.append(y0 + c[0] / 2 + h); d.append((i % 2) * A / 2 + A / 4); l.append(m + 1)
        y0 += c[0]
    x, y = np.array(x), np.array(y); l = np.array(l)
    if move is not None: x, y = x + move[:, 0], y + move[:, 1]
    return np.array(e), x % (nx * B), y % y0, np.array(d), np.array([1, 0, 2, 0, 1])[l - 1], l, (nx * B, y0, A)


def vary(o):
    """Another crystal: layer heights changed by 10-25 pm rms, differently in each packet, every column moved by up to 15 pm rms."""
    s, w = o.uniform(.10, .25), o.uniform(0, .15); g = o.normal(0, s, 5); h = (g + o.normal(0, s / 2, (3, 5))).clip(-.4, .4); cs = np.array(REF) + h
    for q in range(3): cs[q, 0] = (cs[q, 4] + cs[(q + 1) % 3, 3] + cs[q, 3] + cs[q - 1, 4]) / 2 + 2.6871 + h[q, 0]          # gap changed by h[q, 0]
    return [tuple(c) for c in cs], o.normal(0, w, (90, 2)).clip(-.4, .4)


def scan(e, x, y, d, cell, region=None, step=.2, alpha=25., fp=2, seed=0, sampling=.07, sig=.1, inner=60, NS=NS, batch=96, grid=None):
    """HAADF (inner to the largest angle kept) as fraction of the beam: array (thickness, x, y)."""
    import abtem, ase; abtem.config.set({"device": "gpu", "dask.lazy": False}); ks = NS[-1] // 2
    at = ase.Atoms(list(e), np.stack([x, y, d], 1), cell=cell, pbc=True) * (1, 1, ks); V = abtem.Potential(abtem.FrozenPhonons(at, fp, sigmas=sig, seed=seed), sampling=sampling, slice_thickness=cell[2] / 2, exit_planes=tuple(n - 1 for n in NS), parametrization="lobato", projection="infinite")
    pr = abtem.Probe(energy=200e3, semiangle_cutoff=alpha, defocus=0.); pr.grid.match(V); R = region or cell[:2]; n = grid or [2 * int(np.ceil(r / step / 2)) for r in R]
    m = pr.scan(V, scan=abtem.GridScan((0, 0), R, gpts=n, endpoint=False), detectors=abtem.AnnularDetector(inner=inner, outer=None), max_batch=batch); a = m.array; return np.asarray(a.get() if hasattr(a, "get") else a)
