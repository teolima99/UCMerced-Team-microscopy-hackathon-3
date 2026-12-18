"""Scans that skip part of the image. All but `pixels` can be run by a scan generator that accepts line positions."""
import numpy as np


def mask(kind, f, n=512, seed=0):
    rng = np.random.default_rng([seed, int(f * 1000)])
    m = np.zeros((n, n), bool)
    s = 1 / f
    k = int(round(n * f))
    if kind == "regular":                                  # evenly spaced lines
        m[np.unique(np.round((np.arange(k) + .5) * s - .5).astype(int).clip(0, n - 1))] = True
    elif kind == "jittered":                               # one line at a random place in every band
        e = np.round(np.linspace(0, n, k + 1)).astype(int)
        m[[rng.integers(a, b) for a, b in zip(e[:-1], e[1:])]] = True
    elif kind == "random":                                 # lines anywhere
        m[rng.choice(n, k, replace=False)] = True
    elif kind == "linehop":                                # the beam follows a line and hops at random inside its band (Kovarik 2016)
        e = np.round(np.linspace(0, n, k + 1)).astype(int)
        for a, b in zip(e[:-1], e[1:]):
            m[rng.integers(a, b, n), np.arange(n)] = True
    elif kind == "pixels":
        m.ravel()[rng.choice(n * n, int(n * n * f), replace=False)] = True
    return m
