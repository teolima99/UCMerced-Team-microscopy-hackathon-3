"""Learned competitor: gradient boosting on the local history of the wall, trained on pairs of past frames only."""
import numpy as np
from scipy import ndimage as ni
from sklearn.ensemble import HistGradientBoostingClassifier

import forecast as F


def features(D, last, h):
    """One row per pixel still unswitched at frame `last`; nothing later than `last` is read."""
    m, x = D["m"], D["x"]
    now = m[last]
    d = F.distance(now)
    s5, s2 = F.local_speed(m, last, min(5, last), 8), F.local_speed(m, last, 2, 4)
    sig = ni.gaussian_filter(x[last - 1:last + 1].mean(0), 2)
    thick = ni.maximum_filter(d, 15)
    gy, gx = np.gradient(ni.gaussian_filter(d, 1.5))
    age = np.full(now.shape, float(h / last))
    f = [d, s5, s2, d / (s5 * h + .5), d / (s2 * h + .5), sig, thick, np.hypot(gy, gx), age, np.full(now.shape, float(h))]
    return np.stack(f, -1)[now]


def forecast(D, last, end, first=4, seed=0):
    X, y = [], []
    rng = np.random.default_rng(seed)
    for a in range(first, last):
        for b in range(a + 1, last + 1):
            f, t = features(D, a, b - a), ~D["m"][b][D["m"][a]]
            i = rng.choice(len(t), min(1500, len(t)), replace=False)
            X.append(f[i]); y.append(t[i])
    g = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=8, learning_rate=.06, min_samples_leaf=400, random_state=seed)
    g.fit(np.concatenate(X), np.concatenate(y))
    out, prev = [], D["m"][last].copy()
    for h in range(1, end - last + 1):
        q = np.zeros_like(prev)
        q[D["m"][last]] = g.predict(features(D, last, h)) == 0
        prev = prev & q                                                    # a switched pixel stays switched
        out.append(prev.copy())
    return np.stack(out)
