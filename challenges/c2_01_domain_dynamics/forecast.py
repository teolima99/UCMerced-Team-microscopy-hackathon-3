"""Forecast of the HH series: from the last training frame and the bias programme, where will the walls be?

Every method gives one map per future frame, without looking at any of them.
Usage: python forecast.py decoded.npz results.json
"""
import json
import sys

import numpy as np
from scipy import ndimage as ni
from scipy.optimize import least_squares

import walls as W

# ---- how far: mean retreat of the walls per frame ---------------------------------------------------------------
# V = tip bias of the frame, n = number of frames since the start (elapsed passes of the tip)
LAWS = {
    "constant": (lambda p, v, n: p[0] + 0 * v, [10.]),
    "creep": (lambda p, v, n: p[0] * np.exp(-p[1] / v), [20., 3.]),                     # Tybell 2002, mu = 1
    "ageing": (lambda p, v, n: p[0] * n ** -p[1], [20., .3]),
    "creep + ageing": (lambda p, v, n: p[0] * np.exp(-p[1] / v) * n ** -p[2], [60., 5., .5]),
}


def retreat(m, area=None):
    """Net retreat in nm for each frame step: lost area / wall length."""
    area = np.ones_like(m[0]) if area is None else area
    a = (m & area).sum((1, 2)) * W.PX ** 2
    return 1e3 * (a[:-1] - a[1:]) / np.array([W.wall_length(x & area) for x in m[:-1]])


def fit_law(name, r, v, n):
    f, p0 = LAWS[name]
    s = least_squares(lambda p: f(p, v, n) - r, p0, loss="soft_l1", f_scale=5., bounds=(0, np.inf), x_scale=np.maximum(p0, .1))
    return s.x


# ---- where: distance of every unswitched pixel from its wall, and how fast that piece of wall was moving ---------
def distance(m):
    return ni.distance_transform_edt(m) - .5


def local_speed(m, last, k, smooth):
    """Retreat (pixels per frame) over the last k steps of the piece of wall nearest to each pixel."""
    now = m[last]
    old = ni.distance_transform_edt(m[last - k]) - ni.distance_transform_edt(~m[last - k])
    old -= .5 * np.sign(old)                                               # pixels from the old wall, > 0 unswitched
    inside = now & ~ni.binary_erosion(now, border_value=1)                 # unswitched pixels that touch the wall
    speed = np.where(inside, old - .5, 0) / k                              # 0 for a wall that did not move
    w = ni.gaussian_filter(inside.astype(float), smooth, truncate=3)
    speed = np.maximum(ni.gaussian_filter(speed, smooth, truncate=3) / np.maximum(w, 1e-9), 0)
    _, (iy, ix) = ni.distance_transform_edt(~inside, return_indices=True)
    return speed[iy, ix]


def forecast(m, v, last, end, law, k=None, smooth=3, start=1):
    """Maps for frames last+1 .. end. k = None: the same speed for all the walls."""
    n = np.arange(len(v))
    r = retreat(m[:last + 1])
    use = slice(start, None)
    f = LAWS[law][0]
    p = fit_law(law, r[use], v[1:last + 1][use], n[1:last + 1][use])
    fut = np.arange(last + 1, end + 1)
    d = distance(m[last])
    if k is None:
        travel = np.cumsum(f(p, v[fut], n[fut])) / 1e3 / W.PX
        return np.stack([m[last] & (d >= t) for t in travel]), p
    win = np.arange(last - k + 1, last + 1)
    gain = np.cumsum(f(p, v[fut], n[fut])) / np.mean(f(p, v[win], n[win]))  # = number of frames for the constant law
    s = local_speed(m, last, k, smooth)
    return np.stack([m[last] & (d >= s * g) for g in gain]), p


def score(pred, true, area=None):
    area = np.ones_like(true[0]) if area is None else area
    wrong = ((pred != true) & area).sum((1, 2)) * W.PX ** 2
    da = ((pred & area).sum((1, 2)) - (true & area).sum((1, 2)).astype(float)) * W.PX ** 2
    return dict(wrong=float(wrong.mean()), wrong_last=float(wrong[-1]), area_err=float(np.abs(da).mean()), area_err_last=float(da[-1]))


def methods(ks=(None,)):
    return [(law, k) for k in ks for law in LAWS]


if __name__ == "__main__":
    D = W.load(sys.argv[1])
    m, v = D["m"], D["v"]
    print("INNER SPLIT: fit on frames 0-14, forecast 15-21")
    hold = np.repeat(m[14][None], 7, 0)
    print("nothing moves", score(hold, m[15:22]))
    for law, k in methods((None, 3, 5, 7, 10)):
        for sm in ((3,) if k is None else (2, 4, 8)):
            q, p = forecast(m, v, 14, 21, law, k, sm)
            s = score(q, m[15:22])
            print(f"{law:15s} k={k} smooth={sm} wrong {s['wrong']:.3f} last {s['wrong_last']:.3f} area {s['area_err']:.3f} p={np.round(p, 2)}")
