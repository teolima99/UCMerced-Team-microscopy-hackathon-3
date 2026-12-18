"""The simple method: threshold each scan alone.

Subtract the median of each line, smooth (1 nm), divide by the scatter of the scan, take the strongest spot above the
threshold; if none passes, keep the last position. Same smoothing and same closed zones as the tracker.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

THRESHOLD = 6.0    # best of 3 to 13 on data set 1, see tune_baseline.py


def zmaps(trace, retrace, px, mask):
    im = (np.asarray(trace) + np.asarray(retrace)) / 2
    flat = im - np.median(im, axis=2, keepdims=True)
    out = np.empty_like(flat)
    for i, f in enumerate(flat):
        g = gaussian_filter(f, 1.0 / px)
        ok = ~mask[i]
        out[i] = np.where(ok, (g - np.median(g[ok])) / (1.4826 * np.median(np.abs(g[ok] - np.median(g[ok])))), 0)
    return out


def track(z, px, threshold=None):
    """Strongest spot of each scan: positions (nm; nan before the first detection) and which scans had a detection."""
    threshold = THRESHOLD if threshold is None else threshold
    pos, seen, last = [], [], (np.nan, np.nan)
    for m in z:
        j, i = np.unravel_index(np.abs(m).argmax(), m.shape)
        hit = abs(m[j, i]) > threshold
        if hit:
            last = ((j + .5) * px, (i + .5) * px)
        pos.append(last)
        seen.append(hit)
    return np.array(pos), np.array(seen)
