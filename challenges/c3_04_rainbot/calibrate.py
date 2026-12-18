"""Measure, without any colour target, how much the plastic glows with its neighbours' colour (B) and the plate's fixed pattern.

    python calibrate.py            all production photos -> submission/params.npz
    python calibrate.py green      leave this colour's photos out -> prints only (held-out check)

B is the value for which the 15 plastic spots of one photo agree best about the light.
"""
import os
import sys

import numpy as np

from common import HERE, PHOTOS, WELLS, photo

PARAMS = os.path.join(HERE, "submission", "params.npz")
if not os.path.exists(PARAMS):
    np.savez(PARAMS, b=0.0, pattern=np.zeros(15))
from common import our_filter  # noqa: E402

F = our_filter()


def spots_and_wells(p):
    im, c = photo(p), [p["wells"][w] for w in WELLS]
    return F.plastic_spots(im, c), F.well_medians(im, c, p["radius"])


def disagreement(v, pattern, data, b):
    level, slope = v
    s, w = data
    g = F.to_linear(w).reshape(4, 6, 3)
    glow = (g[:-1, :-1] + g[1:, :-1] + g[:-1, 1:] + g[1:, 1:]).reshape(-1, 3) / 4
    return np.log(np.maximum(F.to_linear(s) - b * glow, 1e-3)) - level - (F.NODE_X * slope[0] + F.NODE_Y * slope[1])[:, None] - pattern[:, None]


def fit(data):
    best = None
    for b in np.arange(0, 0.451, 0.05):
        pattern = np.zeros(15)
        for _ in range(4):
            r = np.array([disagreement(F.light(*d, b, pattern), pattern, d, b) for d in data])
            pattern = pattern + np.median(r.mean(2), axis=0)
        r = np.array([disagreement(F.light(*d, b, pattern), pattern, d, b) for d in data])
        e = float(np.mean(abs(r)))
        if best is None:
            zero = e
        if best is None or e < best[0]:
            best = (e, b, pattern)
    return best + (zero,)


def readings(skip=None):
    return [spots_and_wells(p) for p in PHOTOS if p["set"].startswith("production") and not p["anomalies"] and p["file"].endswith("05.jpg")
            and p["set"] != f"production_{skip}"]


if __name__ == "__main__":
    skip = sys.argv[1] if len(sys.argv) > 1 else None
    e, b, pattern, zero = fit(readings(skip))
    print(f"left out {skip}: B = {b:.2f}; the plastic spots disagree by {100 * zero:.1f} % without the glow, {100 * e:.1f} % with it")
    if skip is None:
        old = dict(np.load(PARAMS))
        old.update(b=b, pattern=pattern)
        np.savez(PARAMS, **old)
