"""What does each real channel contain? No truth is needed here.
1. Repeatable share of the variance: odd and even scan lines see the same grains with independent noise.
2. Share of that repeatable signal which local topography already explains (linear filter of the height image, fitted on
   one half of the image and tested on the other half): the rest is new information, or non-linear topographic crosstalk.
3. Contrast at the grooves of the height image, against the same grooves shifted at random (null)."""
import json
import sys

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

from data import load_all


def height_watershed(h, sigma=1.0, depth=0.4, wide=6):
    """The baseline: band-pass, take maxima that rise `depth` (in units of image rms) above their saddle, flood."""
    g = ndi.gaussian_filter(h, sigma) - ndi.gaussian_filter(h, wide)
    g = g / g.std()
    return watershed(-g, label(h_maxima(g, depth)))


def edges(lab):
    e = np.zeros(lab.shape, bool)
    d = lab[:, 1:] != lab[:, :-1]
    e[:, 1:] |= d
    d = lab[1:] != lab[:-1]
    e[1:] |= d
    return e


def bandpass(z):
    return ndi.gaussian_filter(z, 1.0) - ndi.gaussian_filter(z, 12)


def odd_even(z):
    """Correlation between interleaved half images, after interpolating the odd rows to the even rows."""
    z = z - ndi.gaussian_filter(z, 12)
    z = ndi.gaussian_filter1d(z, 1.0, axis=1)
    e = z[2:-2:2]
    o = 0.5 * (z[1:-3:2] + z[3:-1:2])
    return float(np.corrcoef(e.ravel(), o.ravel())[0, 1])


def topo_explained(z, h, r=4):
    """Cross-validated R2 of a (2r+1)^2 linear filter on the height, for the band-passed channel."""
    z, h = bandpass(z), bandpass(h) / h.std()
    X = np.stack([np.roll(h, (dy, dx), (0, 1)) for dy in range(-r, r + 1) for dx in range(-r, r + 1)], -1)
    m = slice(8, -8)
    pred, true = [], []
    for tr, te in ((slice(8, 120), slice(136, 248)), (slice(136, 248), slice(8, 120))):
        A, b = X[tr, m].reshape(-1, X.shape[-1]), z[tr, m].ravel()
        w = np.linalg.solve(A.T @ A + 1e-2 * len(A) * np.eye(A.shape[1]), A.T @ b)
        pred.append((X[te, m] @ w).ravel())
        true.append(z[te, m].ravel())
    return float(1 - np.mean((np.concatenate(pred) - np.concatenate(true)) ** 2) / np.var(np.concatenate(true)))


def groove_contrast(z, lab, rng, n=200):
    """Mean of the channel on the grooves minus inside the grains, in units of the channel rms, with a z-score from shifts."""
    z = bandpass(z)
    z = z / z.std()
    d = ndi.distance_transform_edt(~edges(lab))
    on, off = d <= 1, d >= 3
    f = lambda a: a[on].mean() - a[off].mean()
    null = [f(np.roll(z, rng.integers(20, 236, 2), (0, 1))) for _ in range(n)]
    prof = [float(z[(d >= k - 0.5) & (d < k + 0.5)].mean()) for k in range(6)]
    return float(f(z)), float((f(z) - np.mean(null)) / np.std(null)), prof


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    res = {}
    for (film, pos), v in load_all().items():
        lab = height_watershed(v["height"])
        print(film, pos, "baseline grains", lab.max())
        for ch, z in v.items():
            c, s, prof = groove_contrast(z, lab, rng)
            res[f"{film}{pos}_{ch}"] = r = dict(odd_even=odd_even(z), topo_r2=topo_explained(z, v["height"]), contrast=c, score=s, profile=prof)
            print(f"   {ch:10s} odd/even {r['odd_even']:.2f}  topo R2 {r['topo_r2']:.2f}  groove contrast {c:+.2f} rms (z {s:+.1f})", np.round(prof, 2))
    json.dump(res, open(sys.argv[1], "w"), indent=1)
