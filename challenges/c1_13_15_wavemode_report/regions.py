"""Two regions or one? A threshold always splits a map, also a map of one material, so the split must pass four tests before we call it two materials."""
import numpy as np
from scipy.ndimage import median_filter
from sklearn.metrics import adjusted_rand_score as ARI

LIMITS = dict(gap=0.10, separation=3.0, repeat=0.5, bands=0.6)      # set by hand on the polymer maps 0-6; robustness.py measures how often they are wrong


def otsu(v, nb=256):
    v = v[np.isfinite(v)]; h, e = np.histogram(v, nb); c = (e[1:] + e[:-1]) / 2; w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1); m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1); return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])

def mad(v): return 1.4826 * float(np.median(np.abs(v - np.median(v)))) + 1e-9

def fill(v): return np.where(np.isfinite(v), v, np.nanmedian(v))

def blocks(shape, n=16):
    """block number of every pixel: neighbouring pixels are not independent, so the bootstrap draws whole blocks"""
    return (np.arange(shape[0])[:, None] * n // shape[0]) * n + np.arange(shape[1])[None] * n // shape[1]

def boot_median(v, mask, reps=200, seed=0, n=16):
    """(median, low, high): 95 % interval of the median of v inside mask, by drawing n x n blocks of the map with replacement"""
    rng = np.random.default_rng(seed); b = blocks(v.shape, n)[mask]; x = v[mask]; ok = np.isfinite(x); b, x = b[ok], x[ok]
    if len(x) < 20: return (np.nan,) * 3
    o = np.argsort(x); x, b = x[o], b[o]; med = []
    for _ in range(reps):
        w = np.cumsum(np.bincount(rng.integers(0, n * n, n * n), minlength=n * n)[b])
        if w[-1]: med.append(x[np.searchsorted(w, w[-1] / 2)])
    return float(np.median(x)), *(float(q) for q in np.percentile(med, [2.5, 97.5]))

def explained(c):
    """share of the class map explained by the line alone and by the column alone (scan bands, drift)"""
    c = c.astype(float); t = c.var() + 1e-12; return float(c.mean(1).var() / t), float(c.mean(0).var() / t)

def split(slope, adhesion, slope_back=None, threshold=None):
    """slope, adhesion: maps of the forward scan; slope_back: the backward scan. Returns the stiff mask, the numbers of the four tests and the verdict."""
    s = median_filter(fill(slope), 3); th = otsu(s) if threshold is None else threshold; stiff = s > th; r = dict(threshold=th, stiff=stiff, share=float(stiff.mean()))
    if min(stiff.sum(), (~stiff).sum()) < 30: return dict(r, two=False, tests={}, why=['fewer than 30 pixels on one side of the threshold'])
    a, b = s[stiff], s[~stiff]; gap = float(np.median(a) - np.median(b)); sep = gap / np.sqrt((mad(a) ** 2 + mad(b) ** 2) / 2); rr, cc = explained(stiff)
    rep = float(ARI(stiff.ravel(), (median_filter(fill(slope_back), 3) > th).ravel())) if slope_back is not None else np.nan
    hi, lo = boot_median(adhesion, stiff), boot_median(adhesion, ~stiff)
    t = dict(gap=gap, separation=float(sep), repeat=rep, line=rr, column=cc, adhesion_differs=bool(hi[1] > lo[2] or lo[1] > hi[2])); why = []
    if gap < LIMITS['gap']: why.append('the two sides differ by only %.2f in slope' % gap)
    if sep < LIMITS['separation']: why.append('the two sides are not separate populations (distance %.1f widths)' % sep)
    if rep < LIMITS['repeat']: why.append('the backward scan gives another split (agreement %.2f)' % rep)
    if max(rr, cc) > LIMITS['bands']: why.append('the split follows scan lines or columns (%.0f %% explained)' % (100 * max(rr, cc)))
    if not why and not t['adhesion_differs']: why.append('adhesion does not confirm the split')
    return dict(r, two=not why, tests=t, why=why)
